"""Hero/teaser image for the Bangladesh v2 manuscript (PRELIMINARY, not for distribution).

Run:
  soffice --headless --convert-to pdf --outdir $SCRATCH <v2>.docx
  uv run --no-project --with pillow --with numpy --with pymupdf --with cairosvg --with pandas \
      python studies/2026-BGD/scripts/make_v2_hero.py $SCRATCH/BD_RESource_E360_2026-12-05_v2.pdf [--theme light]

Numbers come from _Table_National.csv and _Table_WeatherYear_Sensitivity.csv (v2 folder).
"""
import argparse
import io
import sys
from pathlib import Path

import cairosvg
import fitz
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
LOGO = ROOT / "src/RESource/assets/logo/logo_dash_mark_light.svg"
ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--theme", choices=["dark", "light"], default="dark")
ARGS = ap.parse_args()
PDF = Path(ARGS.pdf)
LIGHT = ARGS.theme == "light"
SUFFIX = "_Light" if LIGHT else ""
PAGES = [1, 8, 16, 19, 20, 21]  # title, results table, policy, Fig1, Fig2-3 map, Fig4-5 weather
W, H = 3840, 2160
F = "/usr/share/fonts/truetype/lato/Lato-{}.ttf"


def font(style, size):
    return ImageFont.truetype(F.format(style), size)


# ---- numbers --------------------------------------------------------------
nat = pd.read_csv(V2 / f"{STEM}_Table_National.csv").set_index("tech")
wy = pd.read_csv(V2 / f"{STEM}_Table_WeatherYear_Sensitivity.csv")
pv_gw = nat.loc["solar", "capacity_MW"] / 1000
wind_pass = nat.loc["wind", "filtered_share_of_unfiltered_pct"]
w = wy[(wy.region == "BGD") & (wy.tech == "wind") & (wy.basis == "stored")]
wind_swing = w.annual_energy_GWh_pct_vs_2024.abs().max()
hook = (f"{pv_gw:.1f} GW of PV potential  ·  only {wind_pass:.1f} % of wind clears CF 15 %"
        f"  ·  weather moves wind energy by up to {wind_swing:.0f} %")

# ---- theme ----------------------------------------------------------------
if LIGHT:
    INK, SUB, MUTED = (16, 32, 64), (52, 70, 100), (110, 125, 150)
    AMBER, NOTE = (232, 150, 20), (176, 104, 0)
    top, bot = np.array([246, 247, 249]), np.array([232, 236, 242])
    glow_rgb = np.array([6, 4, 0])
    SHADOW = (40, 60, 100)
    SH_ALPHA, SH_BLUR = 0.28, 40
else:
    INK, SUB, MUTED = (255, 255, 255), (205, 220, 240), (150, 170, 200)
    AMBER = NOTE = (245, 176, 65)
    top, bot = np.array([8, 20, 44]), np.array([18, 44, 86])
    glow_rgb = np.array([10, 24, 40])
    SHADOW = (0, 0, 0)
    SH_ALPHA, SH_BLUR = 0.55, 45

# ---- background -----------------------------------------------------------
y = np.linspace(0, 1, H)[:, None]
x = np.linspace(0, 1, W)[None, :]
t = np.clip(0.6 * y + 0.4 * x, 0, 1)[..., None]
bg = top * (1 - t) + bot * t
glow = np.exp(-(((x - 0.68) / 0.35) ** 2 + ((y - 0.5) / 0.45) ** 2))[..., None]
bg = np.clip(bg + glow * glow_rgb, 0, 255).astype(np.uint8)
canvas = Image.fromarray(bg).convert("RGBA")


def perspective_coeffs(dst, src):
    A, B = [], []
    for (xd, yd), (xs, ys) in zip(dst, src):
        A += [[xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd], [0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd]]
        B += [xs, ys]
    return np.linalg.solve(np.array(A, float), np.array(B, float))


def quad_point(q, u, v):
    """Approximate canvas position of page fraction (u, v) inside quad q (TL, TR, BR, BL)."""
    tl, tr, br, bl = map(np.array, q)
    return tuple((1 - v) * ((1 - u) * tl + u * tr) + v * ((1 - u) * bl + u * br))


doc = fitz.open(PDF)
ph = 1500  # page height on canvas
FIG_PAGES = {19, 20, 21}


def load(p, dpi):
    pix = doc[p - 1].get_pixmap(dpi=dpi)
    im = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA")
    return im.resize((int(ph * im.width / im.height), ph), Image.LANCZOS)


# layout: (page, centre x, centre y, scale, blur px, fade 0..1)
if LIGHT:
    layout = [(1, 1640, 1020, 0.66, 2.6, 0.45), (16, 1900, 1010, 0.68, 2.6, 0.40),
              (8, 2160, 1000, 0.70, 2.6, 0.35), (19, 2470, 1060, 0.80, 1.4, 0.0),
              (21, 2820, 1075, 0.85, 1.4, 0.0), (20, 3220, 1090, 0.90, 1.4, 0.0)]
else:
    order = [1, 19, 8, 21, 16, 20]
    layout = [(p, 1680 + k * 290, 1080 + (k - 3) * 18, 0.78 + 0.05 * k, 2.2, 0.0)
              for k, p in enumerate(order)]

quads = {}
for p, cx, cy, sc, blur, fade in layout:
    im = load(p, 100 if (LIGHT and p in FIG_PAGES) else 80)
    if LIGHT:  # thin grey edge so white pages hold against the light background
        ImageDraw.Draw(im).rectangle((0, 0, im.width - 1, ph - 1), outline=(200, 206, 216), width=4)
    if fade:
        im = Image.blend(im, Image.new("RGBA", im.size, tuple(int(c) for c in top) + (255,)), fade)
    pw = im.width
    skew = 0.10  # right edge shorter -> rotated in depth
    w2, h2 = pw * sc, ph * sc
    x0, y0 = cx - w2 / 2, cy - h2 / 2
    dst = [(x0, y0), (x0 + w2 * 0.92, y0 + h2 * skew / 2),
           (x0 + w2 * 0.92, y0 + h2 * (1 - skew / 2)), (x0, y0 + h2)]
    quads[p] = dst
    src = [(0, 0), (pw, 0), (pw, ph), (0, ph)]
    c = perspective_coeffs(dst, src)
    warped = im.transform((W, H), Image.PERSPECTIVE, tuple(c), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    a = warped.split()[3]
    sh = Image.new("RGBA", (W, H), SHADOW + (0,))
    sh.putalpha(a.point(lambda v: int(v * SH_ALPHA)))
    sh = sh.transform((W, H), Image.AFFINE, (1, 0, -40, 0, 1, -50)).filter(ImageFilter.GaussianBlur(SH_BLUR))
    canvas = Image.alpha_composite(canvas, sh)
    canvas = Image.alpha_composite(canvas, warped)

# left text panel fade
fade = np.clip(1 - (x - 0.30) / 0.12, 0, 1) * 0.92
panel = np.zeros((H, W, 4), np.uint8)
panel[..., :3] = top
panel[..., 3] = (np.broadcast_to(fade, (H, W)) * 255).astype(np.uint8)
canvas = Image.alpha_composite(canvas, Image.fromarray(panel))

d = ImageDraw.Draw(canvas)

# callouts (light theme): pill + thin leader line onto the front figures
if LIGHT:
    pf = font("Bold", 38)
    for label, page, (u, v), (lx, ly), col in [
        ("Land eligibility map", 20, (0.30, 0.22), (2850, 150), (0, 114, 178)),
        ("Weather-year sensitivity", 21, (0.25, 0.64), (2250, 1900), (213, 94, 0)),
    ]:
        tx, ty = quad_point(quads[page], u, v)
        tw = d.textlength(label, font=pf)
        bx0, by0, bx1, by1 = lx, ly, lx + tw + 56, ly + 70
        ax = min(max(tx, bx0 + 30), bx1 - 30)
        ay = by1 if ty > by1 else by0
        d.line((ax, ay, tx, ty), fill=col, width=4)
        d.ellipse((tx - 12, ty - 12, tx + 12, ty + 12), fill=col, outline="white", width=4)
        d.rounded_rectangle((bx0, by0, bx1, by1), 35, fill=col)
        d.text((bx0 + 28, by0 + 12), label, font=pf, fill="white")

L = 220
# logo (mark only; built-in small wordmark cropped) + wordmark
logo = Image.open(io.BytesIO(cairosvg.svg2png(url=str(LOGO), output_width=200))).convert("RGBA")
logo = logo.crop((0, 0, 200, 158))
canvas.alpha_composite(logo, (L, 215))
d.text((L + 230, 250), "RESource", font=font("Bold", 96), fill=INK)
# preliminary tag
tag = "PRELIMINARY"
tf = font("Black", 40)
tw = d.textlength(tag, font=tf)
if LIGHT:
    d.rounded_rectangle((L, 520, L + tw + 60, 590), 12, fill=AMBER)
    d.text((L + 30, 530), tag, font=tf, fill="white")
else:
    d.rounded_rectangle((L, 520, L + tw + 60, 590), 12, outline=AMBER, width=4)
    d.text((L + 30, 530), tag, font=tf, fill=AMBER)
tfont = font("Bold", 104)
lines = ["Wind and solar in", "Bangladesh: where", "the resource is, and", "how much the", "weather moves it"]
yy = 660
for ln in lines:
    d.text((L, yy), ln, font=tfont, fill=INK)
    yy += 124
yy += 50
hf = font("Regular", 50)
for part in hook.split("  ·  "):
    d.ellipse((L, yy + 22, L + 16, yy + 38), fill=AMBER)
    d.text((L + 40, yy), part, font=hf, fill=SUB)
    yy += 76
d.text((L, 1900), "Lead author: Md Eliasinul Islam", font=font("Semibold", 46), fill=INK)
d.text((L, 1970), "Preliminary – not for distribution", font=font("Italic", 36), fill=NOTE)
d.text((W - 900, 2080), "Pages from the manuscript in preparation", font=font("Regular", 30), fill=MUTED)

out = canvas.convert("RGB")
out.save(V2 / f"{STEM}_Hero{SUFFIX}.png", dpi=(300, 300))
li = out.resize((2400, 1350), Image.LANCZOS).crop((0, 48, 2400, 1302))
li.save(V2 / f"{STEM}_Hero{SUFFIX}_LinkedIn.png", dpi=(300, 300))
print(hook)
