"""Regenerate the README's scene-text overview (plot and tables) from results/str/*.json.

    python scripts/update_results.py [--import-from DIR]

To add a model: evaluate it with ``ocrzoo.cli.eval_str --out results/str/<name>.json``, add a line to MODELS and
run this script. It also prints how far each model is from its published scores (results/str/_reference.json).
``--import-from`` first copies result files of known models from another folder.
Writes data/results_light.png, data/results_dark.png and the part of README.md between the results markers.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/str"
U14M, REAL, NP = "Union14M-L-Filter", "real, PARSeq mix †", "not published"

#: result name -> (label, family, training data)
MODELS = {
    "crnn": ("CRNN", "CTC", REAL),
    "svtrv2-t": ("SVTRv2-T", "CTC", U14M),
    "svtrv2-s": ("SVTRv2-S", "CTC", U14M),
    "svtrv2-b": ("SVTRv2-B", "CTC", U14M),
    "openocrv2-ctc": ("OpenOCRv2-CTC", "CTC", "multilingual †"),
    "trba": ("TRBA", "Attention", REAL),
    "vitstr": ("ViTSTR-S", "Transformer", REAL),
    "abinet": ("ABINet", "Transformer", REAL),
    "parseq_tiny": ("PARSeq-Ti", "Transformer", REAL),
    "parseq": ("PARSeq-S", "Transformer", REAL),
    "smtr": ("SMTR", "Transformer", U14M),
    "igtr-pd_60ep": ("IGTR-PD", "Transformer", U14M),
    "igtr-ar_60ep": ("IGTR-AR", "Transformer", U14M),
    "igtr-pd_pt": ("IGTR-PD-PT", "Transformer", "synthetic, then " + U14M),
    "igtr-ar_pt": ("IGTR-AR-PT", "Transformer", "synthetic, then " + U14M),
    "mdiff4str-s": ("MDiff4STR-S", "Transformer", U14M),
    "mdiff4str-b": ("MDiff4STR-B", "Transformer", U14M),
    "openocrv2-ar": ("OpenOCRv2-AR", "Transformer", "multilingual †"),
    "trocr-base-str": ("TrOCR-base-STR", "Transformer", "synthetic + STR training sets"),
    "easyocr-en": ("EasyOCR (en)", "Package", NP),
    "ppocrv5-mobile-en": ("PP-OCRv5 mobile (en)", "Package", NP),
    "ppocrv5-server": ("PP-OCRv5 server", "Package", NP),
    "ppocrv6-medium": ("PP-OCRv6 medium", "Package", NP),
    "doctr-crnn_vgg16_bn": ("docTR CRNN", "Package", NP),
    "doctr-viptr_tiny": ("docTR VIPTR-Ti", "Package", NP),
    "doctr-vitstr_small": ("docTR ViTSTR-S", "Package", NP),
    "doctr-parseq": ("docTR PARSeq", "Package", NP),
    "paddleocr-vl-1.5": ("PaddleOCR-VL-1.5", "VLM", NP),
    "got-ocr2": ("GOT-OCR2", "VLM", NP),
}
#: same weights as another entry, decoded differently: listed in the table, left out of the plot
TABLE_ONLY = {"IGTR-PD", "IGTR-PD-PT"}
#: labels in the crowded top cluster that go beside their marker: -1 left, 1 right
LABEL_SIDE = {"SVTRv2-B": -1, "IGTR-AR-PT": 1, "IGTR-AR": 1, "MDiff4STR-S": -1, "PARSeq-S": -1}
#: three colours stay distinguishable for colour-blind readers in a scatter plot, so families are grouped
GROUPS = {"CTC": ("CTC", "o"), "Attention": ("Attention / transformer decoder", "s"),
          "Transformer": ("Attention / transformer decoder", "s"), "Package": ("OCR package or VLM", "^"),
          "VLM": ("OCR package or VLM", "^")}
THEMES = {"light": {"bg": "#ffffff", "ink": "#191919", "mute": "#666666", "grid": "#e6e6e6",
                    "c": ["#257de0", "#f47230", "#00b894"]},
          "dark": {"bg": "#191919", "ink": "#efefef", "mute": "#9c9c9c", "grid": "#333333",
                   "c": ["#338ced", "#e76624", "#00a888"]}}


def suite_mean(sets, suite):
    """Mean over a suite's subsets, or None unless all six are given."""
    prefix = {"common": "test/", "u14m": "u14m/"}[suite]
    vals = [v for k, v in sets.items() if k.startswith(prefix)]
    return sum(vals) / 6 if len(vals) == 6 else None


def load():
    refs = json.loads((RESULTS / "_reference.json").read_text())
    raw = json.loads((RESULTS / "_published_here.json").read_text())
    raw |= {p.stem: json.loads(p.read_text()) for p in RESULTS.glob("*.json") if not p.stem.startswith("_")}
    rows = []
    for name, (label, family, data) in MODELS.items():
        r = raw.get(name)
        if r and {"common", "u14m", "ost"} <= r["suites"].keys():
            ref = refs.get(name, {"source": [], "sets": {}})
            paper = {"common": suite_mean(ref["sets"], "common"), "u14m": suite_mean(ref["sets"], "u14m"),
                     "ost": ref.get("ost")}
            rows.append({"paper": paper, "source": ref["source"], "label": label, "family": family, "data": data, "params": r["params_m"],
                         "sample": r.get("sample"), **r["suites"]})
    return sorted(rows, key=lambda r: -r["u14m"])


def place_labels(ax, points, color):
    """Put each label where it hits neither a marker nor an earlier label; far ones get a leader line.

    Labels without a free spot are left out; the README table lists every model.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marks = [ax.transData.transform((x, y)) for x, y, _ in points]
    # wide boxes, so that no label ends up beside another model's marker
    taken = [matplotlib.transforms.Bbox.from_bounds(px - 32, py - 13, 64, 26) for px, py in marks]
    frame = ax.get_window_extent()
    spots = [(8, 0, "left", "center"), (-8, 0, "right", "center"), (0, 8, "center", "bottom"), (0, -8, "center", "top")]
    spots += [(dx, dy, "left" if dx > 0 else "right", "center")
              for d in (14, 24, 36, 48, 62, 78, 96) for dy in (d, -d) for dx in (10, -10, 28, -28, 50, -50)]
    def neighbours(i):
        return -sum(abs(marks[i][0] - x) < 250 and abs(marks[i][1] - y) < 60 for x, y in marks)

    # fixed labels first, then the most crowded points
    for i in sorted(range(len(points)), key=lambda i: (points[i][2] not in LABEL_SIDE, neighbours(i))):
        x, y, text = points[i]
        side = LABEL_SIDE.get(text)
        for dx, dy, ha, va in [(8 * side, 0, "left" if side > 0 else "right", "center")] if side else spots:
            far = abs(dy) > 10
            t = ax.annotate(text, (x, y), (dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9, color=color,
                            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "alpha": 0.5, "shrinkA": 0,
                                        "shrinkB": 4} if far else None)
            t.update_positions(renderer)
            box = matplotlib.text.Text.get_window_extent(t, renderer).padded(2)
            inside = frame.x0 < box.x0 and box.x1 < frame.x1 and frame.y0 < box.y0 and box.y1 < frame.y1
            if side or inside and not any(box.overlaps(b) for j, b in enumerate(taken) if j != i):
                taken.append(box)
                break
            t.remove()
        else:
            print("no room for the label", text)


def plot(rows, mode):
    th = THEMES[mode]
    rows = [r for r in rows if r["label"] not in TABLE_ONLY]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": th["grid"]})
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=170, facecolor=th["bg"])
    ax.set_facecolor(th["bg"])
    names = list(dict.fromkeys(g for g, _ in GROUPS.values()))
    for name, color in zip(names, th["c"]):
        pts = [r for r in rows if GROUPS[r["family"]][0] == name]
        marker = next(m for g, m in GROUPS.values() if g == name)
        ax.scatter([r["params"] for r in pts], [r["u14m"] for r in pts], s=75, color=color, marker=marker,
                   edgecolor=th["bg"], linewidth=1.5, label=name, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1.3, 2000)
    # spaced by error rate (log), because most models sit between 75 and 90 %
    ax.set_yscale("function", functions=(lambda y: -np.log(np.clip(100 - y, 1e-6, None)),
                                         lambda v: 100 - np.exp(-v)))
    ax.set_ylim(5, 91.5)
    yticks = [10, 30, 50, 60, 70, 75, 80, 85, 90]
    ax.set_yticks(yticks, [str(t) for t in yticks])
    ticks = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.grid(color=th["grid"], lw=0.8, zorder=0)
    ax.tick_params(colors=th["mute"], length=0, labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Parameters (millions, log scale)", color=th["mute"], fontsize=10)
    ax.set_ylabel("Union14M-Benchmark word accuracy (%), axis spaced by error rate", color=th["mute"], fontsize=10)
    fig.suptitle("Accuracy on hard scene text against model size", x=0.012, ha="left", color=th["ink"], fontsize=14,
                 fontweight="bold")
    ax.legend(loc="lower right", frameon=False, labelcolor=th["ink"], fontsize=9.5)
    fig.tight_layout()
    place_labels(ax, [(r["params"], r["u14m"], r["label"] + (" *" if r["sample"] else "")) for r in rows], th["ink"])
    fig.savefig(ROOT / f"data/results_{mode}.png", facecolor=th["bg"])
    plt.close(fig)


def table(rows):
    def cell(r, suite):
        paper = r["paper"][suite]
        return f"{r[suite]:.2f}" + (f" ({paper:.1f})" if paper is not None else "")

    out = ["| Model | Family | Params (M) | Common | Union14M | OST | Training data | Published in |",
           "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for r in rows:
        star = " \\*" if r["sample"] else ""
        out.append(f"| {r['label']}{star} | {r['family']} | {r['params']:.1f} | {cell(r, 'common')} "
                   f"| {cell(r, 'u14m')} | {cell(r, 'ost')} | {r['data']} "
                   f"| {', '.join(f'[{n}]' for n in r['source']) or '—'} |")
    return "\n".join(out)


def section(rows):
    best = []
    for family in ["CTC", "Attention", "Transformer", "Package", "VLM"]:
        best += [r for r in rows if r["family"] == family][:1]
    small = [r for r in rows if r["params"] < 10][:1]
    best = sorted({r["label"]: r for r in best + small}.values(), key=lambda r: -r["u14m"])
    sampled = max([r["sample"] or 0 for r in rows])
    notes = ("Word accuracy (%) after the 36-character normalisation. Union14M is the mean of six subsets, without "
             "General. **In brackets: the published value** for the same released weights, averaged over the same "
             "subsets; no brackets means we found none. PARSeq's paper [20] reports the mean of several training runs, "
             "and [21] normalises the text slightly differently. † Trained on public datasets that Union14M also draws from, so some of its test images may have "
             "been seen in training; we have not checked the overlap.")
    if sampled:
        notes += f" \\* Slow model, scored on a fixed random sample of up to {sampled} crops per set, so ±2 points or more."
    return f"""<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/results_dark.png">
  <img src="data/results_light.png" alt="Scatter plot of Union14M accuracy against parameters; the table below has the values" width="850">
</picture>

Best model of each family, plus the best one under 10 M parameters:

{table(best)}

<details>
<summary>All {len(rows)} models</summary>

{table(rows)}

</details>

{notes} Generated by `scripts/update_results.py` from `results/str/`."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--import-from", type=Path)
    a = ap.parse_args()
    if a.import_from:
        for name in MODELS:
            src = a.import_from.expanduser() / f"{name}.json"
            if src.exists():
                (RESULTS / src.name).write_text(src.read_text())
    rows = load()
    for mode in THEMES:
        plot(rows, mode)
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    readme = ROOT / "README.md"
    text = readme.read_bytes().decode()
    head, rest = text.split(start)
    readme.write_bytes((head + start + "\n" + section(rows) + "\n" + end + rest.split(end)[1]).encode())
    for r in rows:
        diff = {k: round(r[k] - v, 2) for k, v in r["paper"].items() if v is not None}
        print(f"{r['label']:22} minus published: {diff or 'no published score'}")
    print(len(rows), "models")


if __name__ == "__main__":
    main()
