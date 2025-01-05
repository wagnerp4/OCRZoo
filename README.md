<div align="center">

# Transformer-Based OCR

**A Modern Framework for Training Transformer-Based Text Detection Models**

[Key Features](#-key-features) •
[Quick Start](#️-quick-start) •
[Supported Datasets](#-supported-datasets) •
[Training Examples](#-training-examples) •
[Inference](#-inference) •
[Data Generation](#-data-generation)

<p align="center">
  <img src="data/logo.png" alt="Project Logo" width="600"/>
</p>

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

</div>

## 🎯 Key Features

- 🚀 **High Performance**: State-of-the-art transformer architectures for OCR
- 🛠️ **Flexible**: Support for multiple datasets (IAM, MNIST, custom data)
- 📊 **Easy Training**: Simple CLI interface with comprehensive configuration options
- 🔄 **Data Generation**: Built-in synthetic data generation capabilities
- 📈 **Monitoring**: Integrated validation and performance tracking


## 🛠️ Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Train using default settings
python train.py --epochs 5 --dataset MNIST --fraction 0.01

# Run inference
python inference.py input.png output/MNIST/.../best_checkpoint_char_acc.pt
```

## 📂 Supported Datasets
1. **IAM Words Dataset** - [Download](https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database)
2. **Synthetic Dataset** - [Download](https://drive.google.com/drive/folders/1Cm01jChTA63NOoM_9WkMBLkBy8XkxSAB) or create your own using the `generator.py` script
3. **MNIST Dataset** - (Auto-downloads)

## 🧪 Training Examples

```sh
# Basic training
python train.py --data data/datasets/oscar_v1.12_5k --epochs 5

# Different datasets
python train.py --data data/datasets/iam_words --epochs 5 --dataset IAM
python train.py --epochs 5 --dataset MNIST --fraction 0.01  # Auto-downloads

# Alternative models
python train.py --data data/datasets/oscar_v1.12_5k --model naver-clova-ix/donut-base --batchsize 1
python train.py --data data/datasets/oscar_v1.12_5k --model facebook/nougat-base --batchsize 4

# Resume from checkpoint
python train.py --data data/datasets/oscar_v1.12_5k \
                --checkpoint data/output/oscar_v1.12_5k/trocr-large-handwritten/e20_lr1e-06_b4_1222/best_checkpoint.pt \
                --epochs 20

# Use config file
python train.py --config data/configs/oscar_config.yaml
```

### Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `data` | Training data directory path | Required |
| `--evaldata` | Evaluation data directory | `data/datasets/balcesu_test` |
| `--output` | Output directory for checkpoints/logs | `data/output` |
| `--checkpoint` | Path to resume training from | `None` |
| `--model` | Model choice (trocr-base/large, handwritten) | `microsoft/trocr-large-handwritten` |
| `--dataset` | Dataset type (IAM/MNIST/custom) | `custom` |
| `--epochs` | Number of training epochs | `5` |
| `--batchsize` | Training batch size | `4` |
| `--lr` | Learning rate | `1e-6` |
| `--lr_patience` | Epochs before LR reduction | `2` |
| `--val_iters` | Evaluation frequency (epochs) | `1` |
| `--num_samples` | Validation samples to display | `10` |

## 🔍 Inference

The inference script supports both images and PDFs, with automatic text detection and recognition:

```bash
# Basic usage
python inference.py input.jpg path/to/checkpoint.pt
python inference.py document.pdf path/to/model_directory

# Examples
python inference.py data/inference/Balcescu.png data\output\oscar_v1.12_5k\trocr-large-handwritten\e17_lr2e-05_b1_fr0.1_tfr1.0_balcesu_test_ckpt_ft\trocr-large-handwritten-best-char_acc.pt
```

### Features
- 🖼️ Supports both images (.jpg, .png) and PDFs
- 📦 Works with both local checkpoints (.pt) and Hugging Face models
- 📏 Automatic bounding box detection for words/lines
- 🔄 Special character handling for Romanian diacritics
- 📊 Built-in evaluation metrics when ground truth is available

### Inference Arguments

| Argument | Description | Required |
|----------|-------------|----------|
| `input_path` | Path to input image or PDF | Yes |
| `model_path` | Path to checkpoint (.pt) or HF model directory | Yes |

### Visualization
Enable `draw=True` in the script to visualize detected bounding boxes on the input document.

## 📦 Data Generation

The `generator.py` script creates synthetic OCR training data. It requires a text dataset (.txt file) and a set of fonts and backgrounds.

First, you need some text data. You can download a sample text dataset in romanian language.
```sh
python data/generation/download_text_dataset.py
```

Next, consider the following input structure:
```sh
generation/
├── assets
    ├── fonts # place your fonts here
    ├── backgrounds # place your backgrounds here
└── data/
    ├── input/
        ├── text-dataset.txt # arbitrary text dataset
    ├── output/
        # empty directory
├── generator.py
```

Generate synthetic dataset:
```sh
python generator.py data/generation/data/input/oscar_text.txt data/generation/data/output/datasetv1 --image_count 50 --sentences_per_page 1 --max_length 100 --characters "ăâîșțĂÂÎȘȚ"
```

Output structure:
```sh
├── output/
    ├── oscar-ocr-v0.1/
      ├── labels.csv
      ├── labels.txt
      └── images/
          ├── image0.png
          ├── image1.png
          └── ...
```

labels.txt:
```sh
{image0.png}\t{text0}
{image1.png}\t{text1}
...
```

You can use the generated dataset for training your OCR model by chosing the `--data` argument to point to the generated dataset and `--dataset` to `custom`.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Acknowledgments

- https://github.com/microsoft/unilm/tree/master/trocr
- https://github.com/naver-ai/donut
- https://github.com/facebookresearch/nougat