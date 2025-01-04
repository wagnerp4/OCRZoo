import os
import time
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import AdamW
from tqdm import tqdm
from transformers import logging
logging.set_verbosity_error()
from collections import defaultdict
missing_tokens_freq = defaultdict(int)

from util import (
    plot_metric, set_seed, load_config, 
    setup_directories, save_checkpoint,
    create_logger, update_tokenizer,
    load_checkpoint, compute_metrics,
)
from models import (
    get_processor_and_model, train_step,
    generate_step,
)
from dataset import (
    create_dataset,
)

def parse_args():
    """Implements CLI and config file system"""
    p = argparse.ArgumentParser('TrOCR Training')
    
    # Config override
    p.add_argument('--config', type=str, default=None, help='YAML config file to override arguments')

    # Data params
    p.add_argument('--data', type=str, help='Directory with labeled image data')
    p.add_argument('--dataset', default='custom', choices=['IAM', 'MNIST', 'custom'])
    p.add_argument('--fraction', type=float, default=1.0, help='Dataset fraction for splits')
    p.add_argument('--testdata', type=str, default=None, help='Optional separate test data directory')
    p.add_argument('--test_frac', type=float, default=1.0, help='Test data fraction if --testdata used')
    
    # Model params
    p.add_argument('--model', default='microsoft/trocr-large-handwritten', choices=[
        'microsoft/trocr-base-stage1', 'microsoft/trocr-large-stage1',
        'microsoft/trocr-base-handwritten', 'microsoft/trocr-large-handwritten',
        'microsoft/trocr-small-handwritten', 'microsoft/trocr-base-printed',
        'microsoft/trocr-small-printed', 'naver-clova-ix/donut-base',
        'naver-clova-ix/donut-base-finetuned-rvlcdip', 'naver-clova-ix/donut-proto',
        'facebook/nougat-base', 'facebook/nougat-small',
        'microsoft/dit-base', 'microsoft/dit-large', 'custom'
    ])
    p.add_argument('--special_chars', nargs='+', 
                   default=["ă", "â", "î", "ș", "ț", "Ă", "Â", "Î", "Ș", "Ț"])
    p.add_argument('--checkpoint', type=str, default=None, help='Load checkpoint')

    # Training params
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batchsize', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-6, help='Learning rate')
    p.add_argument('--lr_patience', type=int, default=2, help='LR scheduler patience')
    p.add_argument('--lr_factor', type=int, default=0.5, help='LR scheduler reduction')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val_iters', type=int, default=1, help='Eval every N epochs')
    p.add_argument('--test_iters', type=int, default=2, help='Test every N epochs')
    p.add_argument('--num_samples', type=float, default=10, help='Samples to print')

    # Output params
    p.add_argument('--output', type=str, default='data/output', help='Output directory')
    p.add_argument('--timestamp', type=bool, default=False, help='Add timestamp to output dir')

    args = p.parse_args()
    if args.config:
        config = load_config(args.config)
        args_dict = vars(args)
        args_dict.update({k: v for k, v in config.items() if v is not None})
    return args

def train(args):
    "Main training function"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name, output_dir = setup_directories(args)
    logger = create_logger(output_dir)
    processor, model = get_processor_and_model(args, logger)
    model.to(device)
    datasets = create_dataset(args, processor, args.fraction, args.test_frac, logger)
    encoding = datasets['train'][0]
    labels = encoding['labels']
    labels[labels == -100] = processor.tokenizer.pad_token_id
    label_str = processor.decode(labels, skip_special_tokens=True)
    train_dataloader = DataLoader(datasets['train'], batch_size=args.batchsize, shuffle=True)
    eval_dataloader = DataLoader(datasets['eval'], batch_size=args.batchsize)
    test_dataloader = DataLoader(datasets['test'], batch_size=args.batchsize)
    update_tokenizer(processor, model, args.special_chars, logger)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience)
    
    train_metrics = {'loss': []}
    val_metrics = {'loss': [], 'char_acc': [], 'wer': []}
    test_metrics = {'loss': [], 'char_acc': [], 'wer': []}
    best_test_loss = float('inf')
    best_test_char_acc = -1.0
    global_step = 0
    epoch = 1
    if args.checkpoint is not None:
        epoch, best_metrics, train_metrics, val_metrics, test_metrics = load_checkpoint(
            args.checkpoint, model, optimizer, scheduler, device, logger
        )
        best_test_loss = best_metrics['loss']
        best_test_char_acc = best_metrics['char_acc']

    # Main training loop
    while True:
        if epoch <= args.epochs:
            model.train()
            running_train_loss = 0.0
            for batch in tqdm(train_dataloader, desc=f"Training Epoch {epoch}", dynamic_ncols=True):

                loss = train_step(model, batch, device, args.model)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                running_train_loss += loss.item()
                train_metrics['loss'].append((global_step, loss.item()))
                global_step += 1

            avg_train_loss = running_train_loss / len(train_dataloader)
            logger.info(f"Train loss after epoch {epoch}: {avg_train_loss}")
        else: 
            logger.info(f"Reached epoch {epoch}. Finishing Training.")
            break

        if epoch % args.val_iters == 0:
            model.eval()
            metrics_totals = {
                'loss': 0.0, 'cer': 0.0, 'wer': 0.0, 
                'acc': 0.0, 'char_acc': 0.0, 'lev_dist': 0.0
            }
            count = 0
            sample_preds, sample_refs, sample_confs = [], [], []
            with torch.no_grad():

                for batch in tqdm(eval_dataloader, dynamic_ncols=True):
                    val_loss = train_step(model, batch, device, args.model)
                    generation_outputs = generate_step(model, batch, device, args.model, model.generation_config)
                    pred_ids = generation_outputs.sequences
                    scores_list = generation_outputs.scores
                    labels_adj = batch["labels"].clone()
                    labels_adj[labels_adj == -100] = processor.tokenizer.pad_token_id
                    # Decode predictions and labels
                    label_str = processor.batch_decode(labels_adj, skip_special_tokens=True)
                    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
                    if len(pred_str) != len(label_str):
                        pred_str = pred_str * len(label_str) if len(pred_str) == 1 else pred_str[:len(label_str)]
                    # Update metrics
                    metrics_totals['loss'] += val_loss
                    batch_metrics = compute_metrics(pred_str, label_str)
                    for name, value in zip(['cer', 'wer', 'acc', 'char_acc', 'lev_dist'], batch_metrics):
                        metrics_totals[name] += value
                    count += 1
                    # Collect samples with confidence scores
                    if len(sample_preds) < args.num_samples:
                        batch_size = pred_ids.size(0)
                        seq_len = pred_ids.size(1)
                        sample_needed = args.num_samples - len(sample_preds)
                        sample_size = min(batch_size, sample_needed)
                        # Compute confidence scores
                        for i in range(sample_size):
                            token_ids = pred_ids[i]
                            token_probs = []
                            for step_idx in range(seq_len - 1):
                                logits = scores_list[step_idx][i]
                                probs = torch.softmax(logits, dim=-1)
                                chosen_token_id = token_ids[step_idx+1]
                                token_prob = probs[chosen_token_id].item()
                                token_probs.append(token_prob)
                            confidence = sum(token_probs) / len(token_probs) if token_probs else 0.0
                            sample_confs.append(confidence)

                        sample_preds.extend(pred_str[:sample_size])
                        sample_refs.extend(label_str[:sample_size])

                        if len(sample_preds) >= args.num_samples:
                            pass

            metrics_avg = {
                k: v / count if count > 0 else 0 
                for k, v in metrics_totals.items()
            }
            val_metrics['loss'].append((global_step, metrics_avg['loss']))
            val_metrics['wer'].append((global_step, metrics_avg['wer']))
            val_metrics['char_acc'].append((global_step, metrics_avg['char_acc']))
            logger.info(
                f"[EVAL] Epoch {epoch} | "
                f"Val Loss: {metrics_avg['loss']:.4f} | "
                f"CER: {metrics_avg['cer']:.4f} | "
                f"WER: {metrics_avg['wer']:.4f} | "
                f"Acc: {metrics_avg['acc']:.4f} | "
                f"CharAcc: {metrics_avg['char_acc']:.4f} | "
                f"LevDist: {metrics_avg['lev_dist']:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.1e}"
            )
            if sample_preds and sample_refs:
                logger.info("[EVAL] Sample Predictions:")
                logger.info("-" * 80)
                logger.info(f"{'Prediction':<35} | {'Reference':<35} | {'Confidence':<8}")
                logger.info("-" * 80)
                for p, r, c in zip(sample_preds, sample_refs, sample_confs):
                    logger.info(f"{p[:35]:<35} | {r[:35]:<35} | {c:.4f}")
                logger.info("-" * 80)
        
        if epoch % args.test_iters == 0:
            model.eval()
            metrics_totals = {
                'loss': 0.0, 'cer': 0.0, 'wer': 0.0, 
                'acc': 0.0, 'char_acc': 0.0, 'lev_dist': 0.0
            }
            count = 0
            sample_preds_test, sample_refs_test, sample_confs_test = [], [], []
            with torch.no_grad():

                for batch in tqdm(test_dataloader, desc=f"Test Epoch {epoch}", dynamic_ncols=True):
                    test_loss = train_step(model, batch, device, args.model)
                    generation_outputs = generate_step(model, batch, device, args.model, model.generation_config)
                    pred_ids = generation_outputs.sequences
                    scores_list = generation_outputs.scores
                    labels_adj = batch["labels"].clone()
                    labels_adj[labels_adj == -100] = processor.tokenizer.pad_token_id
                    label_str = processor.batch_decode(labels_adj, skip_special_tokens=True)
                    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
                    if len(pred_str) != len(label_str):
                        pred_str = pred_str * len(label_str) if len(pred_str) == 1 else pred_str[:len(label_str)]
                    metrics_totals['loss'] += test_loss
                    batch_metrics = compute_metrics(pred_str, label_str)
                    for name, value in zip(['cer', 'wer', 'acc', 'char_acc', 'lev_dist'], batch_metrics):
                        metrics_totals[name] += value
                    count += 1

                    # Collect samples with confidence scores
                    if len(sample_preds_test) < args.num_samples:
                        batch_size = pred_ids.size(0)
                        seq_len = pred_ids.size(1)
                        sample_needed = args.num_samples - len(sample_preds_test)
                        sample_size = min(batch_size, sample_needed)

                        # Compute confidence scores
                        for i in range(sample_size):
                            token_ids = pred_ids[i]
                            token_probs = []
                            for step_idx in range(seq_len - 1):
                                logits = scores_list[step_idx][i]
                                probs = torch.softmax(logits, dim=-1)
                                chosen_token_id = token_ids[step_idx+1]
                                token_prob = probs[chosen_token_id].item()
                                token_probs.append(token_prob)
                            confidence = sum(token_probs) / len(token_probs) if token_probs else 0.0
                            sample_confs_test.append(confidence)

                        sample_preds_test.extend(pred_str[:sample_size])
                        sample_refs_test.extend(label_str[:sample_size])

                        if len(sample_preds_test) >= args.num_samples:
                            pass

            metrics_avg = {
                k: v / count if count > 0 else 0 
                for k, v in metrics_totals.items()
            }
            best_metrics = {
                'loss': best_test_loss,
                'char_acc': best_test_char_acc
            }
            updated_best_metrics = save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=metrics_avg,
                best_metrics=best_metrics,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                output_dir=output_dir,
                model_name=model_name,
                logger=logger
            )
            best_test_loss = updated_best_metrics['loss']
            best_test_char_acc = updated_best_metrics['char_acc']
            
            test_metrics['loss'].append((global_step, metrics_avg['loss']))
            test_metrics['wer'].append((global_step, metrics_avg['wer']))
            test_metrics['char_acc'].append((global_step, metrics_avg['char_acc']))

            scheduler.step(metrics_avg['loss']) # step on test loss

            logger.info(
                f"[TEST] Epoch {epoch} | "
                f"Test Loss: {metrics_avg['loss']:.4f} | "
                f"CER: {metrics_avg['cer']:.4f} | "
                f"WER: {metrics_avg['wer']:.4f} | "
                f"Acc: {metrics_avg['acc']:.4f} | "
                f"CharAcc: {metrics_avg['char_acc']:.4f} | "
                f"LevDist: {metrics_avg['lev_dist']:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.1e}"
            )

            if sample_preds_test and sample_refs_test:
                logger.info("[TEST] Sample Predictions:")
                logger.info("-" * 80)
                logger.info(f"{'Prediction':<35} | {'Reference':<35} | {'Confidence':<8}")
                logger.info("-" * 80)
                for p, r, c in zip(sample_preds_test, sample_refs_test, sample_confs_test):
                    logger.info(f"{p[:35]:<35} | {r[:35]:<35} | {c:.4f}")
                logger.info("-" * 80)
            
            plot_metric(
                train_metrics['loss'], 
                val_metrics['loss'], 
                test_metrics['loss'],
                metric_name="loss", 
                output_dir=output_dir, 
                logger=logger,
                use_log_scale=True
            )
            plot_metric(
                [], [], test_metrics['wer'], metric_name="wer", output_dir=output_dir, 
                logger=logger, show_epoch=True, iters_per_epoch=len(train_dataloader))
            plot_metric(
                [], [], test_metrics['char_acc'], metric_name="char_acc", output_dir=output_dir, 
                logger=logger, show_epoch=True, iters_per_epoch=len(train_dataloader))
        
        epoch += 1

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")

if __name__ == "__main__":
    args = parse_args()
    train(args)


