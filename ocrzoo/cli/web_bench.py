"""Measure an OpenOCR recogniser in the browser with ONNX Runtime Web (WebAssembly and WebGPU).

    python -m ocrzoo.cli.web_bench --config ~/data/ocr/checkpoints/svtrv2_tiny/config.yml \\
        --checkpoint ~/data/ocr/checkpoints/svtrv2_tiny/best.pth --data-root ~/data/ocr/OpenOCR-Data \\
        --name svtrv2_t_ctc --ort-web outputs/web/node_modules/onnxruntime-web/dist --limit 500

Exports a dynamic ONNX graph (plus a float16 copy), writes the preprocessed check crops as one binary file,
serves a small page with the headers multi-threaded WebAssembly needs (COOP/COEP) and opens it in headless
Chrome. The page runs every backend, checks the predictions on the check crops and times batch 1 on fixed
shapes; the timings include copying the output back to JavaScript. Writes ``<json-dir>/<name>_web.json``.
Install the runtime once with ``npm install onnxruntime-web`` (in any folder) and pass its ``dist`` folder.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from ocrzoo.cli.export_bench import export_onnx, machine_info, to_fp16
from ocrzoo.data.datasets.lmdb_dataset import LmdbTextDataset
from ocrzoo.metrics.text_metrics import word_accuracy
from ocrzoo.models.openocr_adapter import msr_tensor

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BACKENDS = ["wasm-1t", "wasm", "webgpu", "webgpu-fp16"]

PAGE = """<!doctype html><meta charset="utf-8"><title>ocrzoo web bench</title><script type="module">
import * as ort from '/ort/ort.all.min.mjs';
ort.env.wasm.wasmPaths = '/ort/';
const cfg = await (await fetch('/cfg.json')).json();
const data = new Float32Array(await (await fetch('/crops.bin')).arrayBuffer());
const post = (path, obj) => fetch(path, {method: 'POST', body: JSON.stringify(obj)});
const out = {userAgent: navigator.userAgent, crossOriginIsolated, cores: navigator.hardwareConcurrency,
             webgpu: !!navigator.gpu, ort: ort.env.versions, backends: {}};
const b = new URLSearchParams(location.search).get('b');  // one backend per page load: wasm threads are fixed at init
{
  try {
    const ep = b.startsWith('wasm') ? 'wasm' : 'webgpu';
    ort.env.wasm.numThreads = b === 'wasm-1t' ? 1 : Math.min(8, navigator.hardwareConcurrency);
    const s = await ort.InferenceSession.create(b.endsWith('fp16') ? '/model_fp16.onnx' : '/model.onnx',
                                                {executionProviders: [ep], graphOptimizationLevel: 'all'});
    const run = async (x, shape) => (await s.run({input: new ort.Tensor('float32', x, shape)})).output;
    const argmax = [];
    let off = 0;
    for (const [h, w] of cfg.shapes) {
      const n = 3 * h * w, y = await run(data.subarray(off, off + n), [1, 3, h, w]);
      off += n;
      const [, T, C] = y.dims, v = y.data, idx = [];
      for (let t = 0; t < T; t++) { let m = 0; for (let c = 1; c < C; c++) if (v[t*C+c] > v[t*C+m]) m = c; idx.push(m); }
      argmax.push(idx);
      if (!out.first) out.first = {nan: v.filter(Number.isNaN).length, max: Math.max(...v), min: Math.min(...v)};
    }
    const lat = {};
    for (const hw of cfg.lat_shapes) {
      const [h, w] = hw.split('x').map(Number), x = new Float32Array(3 * h * w).map(() => Math.random() - 0.5);
      for (let i = 0; i < cfg.warmup; i++) await run(x, [1, 3, h, w]);
      const ts = [];
      for (let i = 0; i < cfg.iters; i++) { const t = performance.now(); await run(x, [1, 3, h, w]); ts.push(performance.now() - t); }
      ts.sort((a, c) => a - c);
      lat[hw] = {median: +ts[ts.length >> 1].toFixed(3), p90: +ts[Math.floor(0.9 * ts.length) - 1].toFixed(3)};
    }
    out.backends[b] = {argmax, latency_ms: lat};
    await s.release();
  } catch (e) { out.backends[b] = {error: String(e).slice(0, 300)}; }
}
await post('/result', out);
</script>"""


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()
        if self.path == "/result":
            self.server.result = body
            self.server.done.set()

    def log_message(self, *a):
        pass


def decode(rec, argmax, num_classes):
    onehot = np.zeros((1, len(argmax), num_classes), dtype=np.float32)
    onehot[0, np.arange(len(argmax)), argmax] = 1
    post = rec.post.ctc_label_decode if rec.has_gtc else rec.post
    return post(torch.from_numpy(onehot))[0][0]


def serve(site):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(site)))
    httpd.result, httpd.done = None, threading.Event()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def run_page(args, httpd, site, backend):
    """Open the page for one backend in a fresh headless Chrome; return its posted result or None."""
    httpd.done.clear()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/index.html?b={backend}"
    # New profile per backend: with a shared one, Chrome restores the previous (killed) run's tab, which then
    # competes for the CPU and may post its result first.
    with tempfile.TemporaryDirectory(prefix="profile-", dir=site, ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([args.chrome, "--headless=new", "--enable-unsafe-webgpu", "--no-first-run",
                                   "--no-default-browser-check", f"--user-data-dir={profile}", url],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            return httpd.result if httpd.done.wait(args.timeout) else None
        finally:
            chrome.terminate()
            chrome.wait(30)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--openocr-root", default=None)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--check-set", default="test/IIIT5k")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ort-web", required=True, help="onnxruntime-web dist folder")
    ap.add_argument("--json-dir", default="outputs/latency")
    ap.add_argument("--backends", nargs="+", default=BACKENDS)
    ap.add_argument("--shapes", nargs="+", default=["32x128", "32x256"])
    ap.add_argument("--max-ratio", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args(argv)

    from ocrzoo.models.openocr_adapter import OpenOCRRecognizer
    rec = OpenOCRRecognizer(args.config, args.checkpoint, openocr_root=args.openocr_root, device="cpu", head="ctc",
                            max_ratio=args.max_ratio)
    model = rec.model.eval()
    ds = LmdbTextDataset(Path(args.data_root).expanduser() / args.check_set, limit=args.limit)
    samples = [ds[i] for i in range(len(ds))]
    labels = [lab for _, lab in samples]
    tensors = [msr_tensor(img, args.max_ratio).numpy() for img, _ in samples]

    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp)
        export_onnx(model, site / "model.onnx")
        to_fp16(site / "model.onnx", site / "model_fp16.onnx")
        with torch.no_grad():
            num_classes = model(torch.zeros(1, 3, 32, 128)).shape[-1]
        np.concatenate([t.ravel() for t in tensors]).astype(np.float32).tofile(site / "crops.bin")
        (site / "cfg.json").write_text(json.dumps({"backends": args.backends, "warmup": args.warmup,
                                                   "iters": args.iters, "lat_shapes": args.shapes,
                                                   "shapes": [list(t.shape[1:]) for t in tensors]}))
        (site / "index.html").write_text(PAGE)
        shutil.copytree(Path(args.ort_web).expanduser(), site / "ort")
        httpd = serve(site)
        res = {"backends": {}}
        try:
            for b in args.backends:
                r = run_page(args, httpd, site, b)
                if r and "userAgent" not in res:
                    res.update({k: v for k, v in r.items() if k != "backends"})
                res["backends"][b] = r["backends"][b] if r else {"error": f"no result within {args.timeout} s"}
                print("browser:", b, "ok" if "error" not in res["backends"][b] else res["backends"][b]["error"],
                      r.get("first") if r else "", flush=True)
        finally:
            httpd.shutdown()
        with torch.no_grad():
            ref = [decode(rec, model(torch.from_numpy(t)[None]).argmax(-1)[0].numpy(), num_classes) for t in tensors]

    result = {"name": args.name, "params_m": round(rec.num_params / 1e6, 2), "check_set": args.check_set,
              "n": len(samples), "warmup": args.warmup, "iters": args.iters, "machine": machine_info(),
              "browser": {k: res.get(k) for k in ("userAgent", "crossOriginIsolated", "cores", "webgpu", "ort")},
              "torch_cpu_acc": round(word_accuracy(ref, labels), 2), "backends": {}}
    for b, r in res["backends"].items():
        if "error" in r:
            result["backends"][b] = r
        else:
            preds = [decode(rec, np.array(a), num_classes) for a in r["argmax"]]
            result["backends"][b] = {"acc": round(word_accuracy(preds, labels), 2),
                                     "agree_with_torch": round(100 * np.mean([p == q for p, q in zip(preds, ref)]), 2),
                                     "latency_ms": r["latency_ms"]}
        print(b, json.dumps(result["backends"][b]), flush=True)
    jd = Path(args.json_dir)
    jd.mkdir(parents=True, exist_ok=True)
    (jd / f"{args.name}_web.json").write_text(json.dumps(result, indent=1))
    print(jd / f"{args.name}_web.json")


if __name__ == "__main__":
    main()
