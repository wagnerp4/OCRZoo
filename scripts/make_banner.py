"""Draw the README banner (data/banner.png): an owl made of glyphs, the title and the model families.

Everything is drawn from code; the only third-party asset is the DejaVu font shipped with matplotlib
(Bitstream Vera / DejaVu licence, free to use in images).

    python scripts/make_banner.py
"""

import random
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFilter, ImageFont

S = 2  # supersampling factor
W, H = 1600, 520
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
BG, BG2 = (22, 58, 46), (26, 66, 52)
CREAM, SAND, AMBER, INK = (243, 234, 215), (214, 196, 160), (232, 163, 61), (16, 36, 29)
FAMILIES = ["CTC", "Attention", "Transformer", "VLM", "Packages"]
GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ăâîșțÄÖÜßéñ"


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size * S)


def owl_masks(cx, cy, r):
    """Body, wing and belly masks for a geometric owl centred at (cx, cy), radius r (final pixels)."""
    def blank():
        return Image.new("L", (W * S, H * S), 0)
    cx, cy, r = cx * S, cy * S, r * S
    body, wing, belly = blank(), blank(), blank()
    d = ImageDraw.Draw(body)
    d.ellipse([cx - r * 0.78, cy - r * 0.95, cx + r * 0.78, cy + r * 1.0], fill=255)
    for sx in (-1, 1):  # ear tufts
        d.polygon([(cx + sx * r * 0.30, cy - r * 0.80), (cx + sx * r * 0.72, cy - r * 1.18),
                   (cx + sx * r * 0.70, cy - r * 0.55)], fill=255)
    dw = ImageDraw.Draw(wing)
    for sx in (-1, 1):
        dw.ellipse([cx + sx * r * 0.52 - r * 0.30, cy - r * 0.15, cx + sx * r * 0.52 + r * 0.30, cy + r * 0.92], fill=255)
    ImageDraw.Draw(belly).ellipse([cx - r * 0.40, cy + r * 0.05, cx + r * 0.40, cy + r * 0.90], fill=255)
    return body, wing, belly


def fill_with_glyphs(img, body, wing, belly, rng, cell=15):
    d = ImageDraw.Draw(img)
    f = font("DejaVuSansMono-Bold.ttf", cell - 2)
    for y in range(0, H * S, cell * S):
        for x in range(0, W * S, int(cell * 0.62) * S):
            p = (x + cell * S // 3, y + cell * S // 2)
            if not body.getpixel(p):
                continue
            if wing.getpixel(p):
                col = rng.choice([AMBER, (205, 140, 52), (176, 120, 46)])
            elif belly.getpixel(p):
                col = rng.choice([CREAM, (250, 244, 230)])
            else:
                col = rng.choice([CREAM, SAND, (228, 214, 186)])
            d.text((x, y), rng.choice(GLYPHS), font=f, fill=col)


def eyes_and_beak(img, cx, cy, r):
    d = ImageDraw.Draw(img)
    cx, cy, r = cx * S, cy * S, r * S
    for sx in (-1, 1):
        ex, ey, er = cx + sx * r * 0.33, cy - r * 0.42, r * 0.27
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=BG, outline=CREAM, width=6 * S)
        d.ellipse([ex - er * 0.62, ey - er * 0.62, ex + er * 0.62, ey + er * 0.62], outline=AMBER, width=4 * S)
        pr = er * 0.30  # pupil drawn as a detection box: the owl reads text
        d.rectangle([ex - pr, ey - pr, ex + pr, ey + pr], outline=AMBER, width=4 * S)
        d.ellipse([ex - pr * 0.45, ey - pr * 0.45, ex + pr * 0.45, ey + pr * 0.45], fill=CREAM)
    d.polygon([(cx - r * 0.09, cy - r * 0.18), (cx + r * 0.09, cy - r * 0.18), (cx, cy + r * 0.02)], fill=AMBER)
    for sx in (-1, 1):  # feet
        for k in (-1, 0, 1):
            fx = cx + sx * r * 0.22 + k * r * 0.07
            d.line([(fx, cy + r * 0.98), (fx, cy + r * 1.10)], fill=AMBER, width=6 * S)


def text_block(img, x0):
    d = ImageDraw.Draw(img)
    title = font("DejaVuSans-Bold.ttf", 132)
    d.text((x0 * S, 96 * S), "OCR", font=title, fill=CREAM)
    d.text((x0 * S + d.textlength("OCR", font=title), 96 * S), "Zoo", font=title, fill=AMBER)
    d.text((x0 * S, 262 * S), "Every family of OCR model, one benchmark.", font=font("DejaVuSans.ttf", 34), fill=SAND)
    f, x, y = font("DejaVuSansMono-Bold.ttf", 26), x0 * S, 350 * S
    for name in FAMILIES:  # zoo enclosure plaques
        w = d.textlength(name, font=f) + 44 * S
        d.rounded_rectangle([x, y, x + w, y + 58 * S], radius=12 * S, fill=CREAM, outline=AMBER, width=3 * S)
        d.text((x + 22 * S, y + 13 * S), name, font=f, fill=INK)
        x += w + 18 * S


def main(out=Path(__file__).resolve().parents[1] / "data/banner.png"):
    rng = random.Random(7)
    img = Image.new("RGB", (W * S, H * S), BG)
    bg = ImageDraw.Draw(img)
    for i in range(0, W * S, 46 * S):  # enclosure bars, faint
        bg.rectangle([i, 0, i + 6 * S, H * S], fill=BG2)
    bg.rectangle([0, 0, W * S, 24 * S], fill=BG2)
    bg.rectangle([0, (H - 24) * S, W * S, H * S], fill=BG2)
    cx, cy, r = 300, 272, 172
    masks = owl_masks(cx, cy, r)
    img.paste(INK, mask=masks[0].filter(ImageFilter.MaxFilter(9)))  # dark silhouette under the glyphs
    fill_with_glyphs(img, *masks, rng, cell=13)
    eyes_and_beak(img, cx, cy, r)
    text_block(img, 600)
    img.resize((W, H), Image.LANCZOS).save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
