"""Export an OpenOCR recogniser to ONNX and measure accuracy and latency per backend (incl. Core ML).

    python -m ocrzoo.cli.export_bench --config ~/data/ocr/checkpoints/svtrv2_tiny/config.yml \\
        --checkpoint ~/data/ocr/checkpoints/svtrv2_tiny/best.pth --data-root ~/data/ocr/OpenOCR-Data \\
        --name svtrv2_t_ctc --out-dir outputs/export

Backends: torch-cpu, torch-mps, ort-cpu, and ONNX Runtime's Core ML provider with each compute-unit setting
(coreml-cpu, coreml-gpu, coreml-ne = CPU + Neural Engine, coreml-all), each also as a float16 graph
(``coreml-ne-fp16`` etc.; the Neural Engine only runs float16). Each backend is checked on a test set
(accuracy, and agreement with the first backend) and timed at batch 1 on fixed shapes after warm-up.

Core ML goes through ONNX Runtime because coremltools needs ``torch.jit.trace`` (removed in PyTorch 2.16) and
its ``torch.export`` path crashes on this model. The Core ML provider needs static shapes, so one static ONNX
file per MSR input shape is exported next to the dynamic one. Writes ``<out-dir>/<name>.onnx``,
``<out-dir>/<name>_static/h{H}_w{W}.onnx`` and ``<json-dir>/<name>.json``.
"""

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ocrzoo.data.datasets.lmdb_dataset import LmdbTextDataset
from ocrzoo.metrics.text_metrics import word_accuracy
from ocrzoo.models.openocr_adapter import msr_shape, msr_tensor

BACKENDS = ["torch-cpu", "torch-mps", "ort-cpu", "coreml-cpu", "coreml-gpu", "coreml-ne", "coreml-all",
            "coreml-cpu-fp16", "coreml-gpu-fp16", "coreml-ne-fp16", "coreml-all-fp16"]
COREML_UNITS = {"coreml-cpu": "CPUOnly", "coreml-gpu": "CPUAndGPU", "coreml-ne": "CPUAndNeuralEngine", "coreml-all": "ALL"}


def machine_info():
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    batt = sh("pmset", "-g", "batt")
    return {"chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "os": platform.platform(),
            "power": "AC" if "AC Power" in batt else "battery" if batt else "?",
            "low_power_mode": "lowpowermode 1" in sh("pmset", "-g").replace("\t", " ").replace("  ", " "),
            "torch": torch.__version__, "threads": torch.get_num_threads()}


def msr_shapes(max_ratio):
    """All MSR input shapes (H, W) for aspect ratios 1..max_ratio."""
    return sorted({(h, w) for w, h in (msr_shape(r * 32, 32, max_ratio) for r in range(1, max_ratio + 1))})


def export_onnx(model, path, shape=None):
    """Dynamic batch/height/width if ``shape`` is None, else a static (1, 3, H, W) graph."""
    x = torch.randn(1, 3, *(shape or (32, 128)))
    dyn = None if shape else {"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 1: "t"}}
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["output"], dynamic_axes=dyn,
                      dynamo=False)


def ort_session(path, units=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = ["CPUExecutionProvider"] if units is None else [
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": units}), "CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=prov)


def make_runner(backend, model, onnx_path, static_dir):
    """Return f(np.ndarray (1, 3, H, W) float32) -> np.ndarray logits."""
    if backend.startswith("torch-"):
        dev = backend.split("-")[1]
        m = model.to(dev)

        def run(x):
            with torch.no_grad():
                y = m(torch.from_numpy(x).to(dev))
            return y.float().cpu().numpy()
        return run
    if backend == "ort-cpu":
        s = ort_session(onnx_path)
        return lambda x: s.run(None, {"input": x})[0]
    sessions = {}

    def run(x):
        hw = x.shape[2:]
        if hw not in sessions:
            fp16 = backend.endswith("-fp16")
            path = static_dir / f"h{hw[0]}_w{hw[1]}{'_fp16' if fp16 else ''}.onnx"
            sessions[hw] = ort_session(path, COREML_UNITS[backend.removesuffix("-fp16")])
        return sessions[hw].run(None, {"input": x})[0]
    return run


def to_fp16(src, dst):
    """float16 weights and activations, float32 input/output (the Neural Engine runs float16 only)."""
    import onnx
    from onnxconverter_common import float16
    onnx.save(float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))


def time_ms(run, shape, warmup, iters):
    x = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    for _ in range(warmup):
        run(x)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        run(x)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median": round(statistics.median(ts), 3), "p90": round(ts[int(0.9 * len(ts)) - 1], 3)}


def decode(rec, logits):
    post = rec.post.ctc_label_decode if rec.has_gtc else rec.post
    return [t for t, _ in post(torch.from_numpy(np.ascontiguousarray(logits)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--openocr-root", default=None)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--check-set", default="test/IIIT5k")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default="outputs/export")
    ap.add_argument("--json-dir", default="outputs/latency")
    ap.add_argument("--backends", nargs="+", default=BACKENDS)
    ap.add_argument("--shapes", nargs="+", default=["32x128", "32x256"], help="HxW for latency, batch 1")
    ap.add_argument("--max-ratio", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args(argv)

    from ocrzoo.models.openocr_adapter import OpenOCRRecognizer
    rec = OpenOCRRecognizer(args.config, args.checkpoint, openocr_root=args.openocr_root, device="cpu", head="ctc",
                            max_ratio=args.max_ratio)
    model = rec.model.eval()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path, static_dir = out / f"{args.name}.onnx", out / f"{args.name}_static"
    export_onnx(model, onnx_path)
    if any(b.startswith("coreml-") for b in args.backends):
        static_dir.mkdir(exist_ok=True)
        lat_shapes = {tuple(map(int, s.split("x"))) for s in args.shapes}
        for hw in sorted(set(msr_shapes(args.max_ratio)) | lat_shapes):
            export_onnx(model, static_dir / f"h{hw[0]}_w{hw[1]}.onnx", shape=hw)
            if any(b.endswith("-fp16") for b in args.backends):
                to_fp16(static_dir / f"h{hw[0]}_w{hw[1]}.onnx", static_dir / f"h{hw[0]}_w{hw[1]}_fp16.onnx")

    ds = LmdbTextDataset(Path(args.data_root).expanduser() / args.check_set, limit=args.limit)
    samples = [ds[i] for i in range(len(ds))]
    labels = [lab for _, lab in samples]
    groups = {}
    for i, (img, _) in enumerate(samples):
        groups.setdefault(msr_shape(*img.size, max_ratio=args.max_ratio), []).append(i)
    tensors = {i: msr_tensor(samples[i][0], args.max_ratio).numpy()[None] for i in range(len(samples))}

    result = {"name": args.name, "config": args.config, "params_m": round(rec.num_params / 1e6, 2),
              "onnx_mb": round(onnx_path.stat().st_size / 2**20, 1), "max_ratio": args.max_ratio,
              "warmup": args.warmup, "iters": args.iters,
              "check_set": args.check_set, "n": len(samples), "machine": machine_info(), "backends": {}}
    ref = None
    for b in args.backends:
        try:
            run = make_runner(b, model, onnx_path, static_dir)
            preds = [None] * len(samples)
            for idx in groups.values():
                for i in idx:  # batch 1: the static Core ML graphs are batch 1, and it is the latency we report
                    preds[i] = decode(rec, run(tensors[i]))[0]
            if ref is None:
                ref = preds
            lat = {s: time_ms(run, (1, 3, *map(int, s.split("x"))), args.warmup, args.iters) for s in args.shapes}
            result["backends"][b] = {"acc": round(word_accuracy(preds, labels), 2),
                                     "agree_with_first": round(100 * np.mean([p == q for p, q in zip(preds, ref)]), 2),
                                     "latency_ms": lat}
        except Exception as e:  # keep going: one broken backend should not lose the others
            result["backends"][b] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(b, json.dumps(result["backends"][b]), flush=True)
    jd = Path(args.json_dir)
    jd.mkdir(parents=True, exist_ok=True)
    (jd / f"{args.name}.json").write_text(json.dumps(result, indent=1))
    print(jd / f"{args.name}.json")


if __name__ == "__main__":
    main()
