"""Evaluate a text recogniser on the standard STR benchmark suites.

Example (SVTRv2-T, OpenOCR checkpoint)::

    python -m ocrzoo.cli.eval_str --data-root ~/data/ocr/OpenOCR-Data \\
        --config ~/data/ocr/checkpoints/svtrv2_tiny/config.yml \\
        --checkpoint ~/data/ocr/checkpoints/svtrv2_tiny/best.pth \\
        --openocr-root path/to/OpenOCR --suites common u14m ost --out outputs/eval/svtrv2_t.json

Other pretrained models (see ``ocrzoo.models.zoo``) need only a name::

    python -m ocrzoo.cli.eval_str --data-root ~/data/ocr/OpenOCR-Data --model parseq --suites common

Protocol (matches SVTRv2 Table 3): OpenOCR test-label filter (ASCII fold, <=25
chars, 94-char set), 36-char word accuracy, arithmetic mean per suite.
"""

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import Subset

from ocrzoo.data.datasets.lmdb_dataset import ImageListDataset, LmdbTextDataset
from ocrzoo.metrics.text_metrics import mean_ned, word_accuracy
from ocrzoo.models.zoo import ZOO, load
from ocrzoo.utils.util import get_device

SUITES = {
    "common": ["test/IIIT5k", "test/SVT", "test/IC13_857", "test/IC15_1811", "test/SVTP", "test/CUTE80"],
    "u14m": [f"u14m/{s}" for s in
             ["curve", "multi_oriented", "artistic", "contextless", "salient", "multi_words", "general"]],
    "ost": ["OST/weak", "OST/heavy"],
    "extra": ["wordart_test", "test/IC13_1015", "test/IC15_2077"],
    "other": ["test/ArT", "test/COCOv1.4", "test/Uber"],
    "ltb": ["ltb/ultra_long_26_35_list.txt", "ltb/ultra_long_36_55_list.txt", "ltb/ultra_long_56_list.txt"],
}


def load_set(root, rel, limit=None):
    path = root / rel
    if path.suffix == ".txt":  # LTB lists: raw labels, no length filter
        return ImageListDataset(path, root=path.parent, limit=limit)
    return LmdbTextDataset(path, limit=limit)


def latency_ms(model, images, warmup=10, runs=100):
    """Median single-image latency (batch 1) after warm-up."""
    imgs = (images * (1 + (warmup + runs) // max(len(images), 1)))[: warmup + runs]
    times = []
    for i, img in enumerate(imgs):
        t = time.perf_counter()
        model.predict([img], batch_size=1)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - t))
    return statistics.median(times)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", choices=list(ZOO), help="pretrained zoo model, instead of --config/--checkpoint")
    ap.add_argument("--config", help="OpenOCR config.yml")
    ap.add_argument("--checkpoint", help="OpenOCR best.pth")
    ap.add_argument("--openocr-root")
    ap.add_argument("--head", choices=["ctc", "gtc"], default="ctc")
    ap.add_argument("--suites", nargs="+", default=["common", "u14m", "ost", "extra"], choices=list(SUITES))
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: OCRZoo device order)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-ratio", type=int, help="MSR aspect cap (default: the config's, 12 for SVTRv2)")
    ap.add_argument("--decoder-opt", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override decoder settings of an OpenOCR config, e.g. ar=true for IGTR-AR")
    ap.add_argument("--name", help="model name to store in the results")
    ap.add_argument("--skip", nargs="*", default=[], help="set paths to leave out, e.g. u14m/general")
    ap.add_argument("--limit", type=int, help="max samples per set (smoke test)")
    ap.add_argument("--sample", type=int, help="evaluate a fixed random sample per set (for slow models)")
    ap.add_argument("--out", help="write results JSON here")
    a = ap.parse_args(argv)
    if (a.config or a.checkpoint) if a.model else not (a.config and a.checkpoint):
        ap.error("give either --model or both --config and --checkpoint")

    device = a.device or str(get_device())
    if a.model:
        model = load(a.model, device)
        info = {"model": a.model, "family": ZOO[a.model][0], "training_data": ZOO[a.model][1]}
    else:
        from ocrzoo.models.openocr_adapter import OpenOCRRecognizer

        model = OpenOCRRecognizer(a.config, a.checkpoint, a.openocr_root, device=device, head=a.head,
                                  max_ratio=a.max_ratio,
                                  decoder_opts=yaml.safe_load("\n".join(o.replace("=", ": ", 1) for o in a.decoder_opt)))
        info = {"model": Path(a.checkpoint).parent.name, "head": a.head, "max_ratio": model.max_ratio}
    if a.name:
        info["model"] = a.name
    root = Path(a.data_root).expanduser()
    result = {**info, "params_m": round(model.num_params / 1e6, 2),
              "device": device, "torch": torch.__version__, "machine": platform.machine(),
              "skipped": a.skip, "sample": a.sample, "limit": a.limit,
              "protocol": "openocr-test-filter, str36 word accuracy, arithmetic mean", "sets": {}, "suites": {}}
    try:
        result["ocrzoo_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                               text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        pass
    sample = None
    for suite in a.suites:
        accs = []
        for rel in [r for r in SUITES[suite] if r not in a.skip]:
            ds = load_set(root, rel, a.limit)
            if a.sample and a.sample < len(ds):
                ds = Subset(ds, sorted(random.Random(0).sample(range(len(ds)), a.sample)))
            preds, labels, dt = [], [], 0.0
            for s in range(0, len(ds), 4096):  # stream: u14m/general alone is 400k crops
                imgs, labs = zip(*(ds[i] for i in range(s, min(s + 4096, len(ds)))))
                t = time.perf_counter()
                preds += model.predict(list(imgs), batch_size=a.batch_size)
                dt += time.perf_counter() - t
                labels += labs
                sample = sample or list(imgs[:20])
            acc = word_accuracy(preds, labels)
            accs.append(acc)
            result["sets"][rel] = {"n": len(ds), "acc": round(acc, 2), "ned": round(mean_ned(preds, labels), 4),
                                   "img_per_s": round(len(ds) / dt, 1)}
            print(f"{rel:40} n={len(ds):>7} acc={acc:6.2f}  ({len(ds) / dt:.0f} img/s)", flush=True)
        result["suites"][suite] = round(sum(accs) / len(accs), 2)
        print(f"== {suite}: {result['suites'][suite]:.2f}", flush=True)
    result["latency_ms_bs1"] = round(latency_ms(model, sample), 2)
    print(f"latency (batch 1, {device}): {result['latency_ms_bs1']} ms")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
