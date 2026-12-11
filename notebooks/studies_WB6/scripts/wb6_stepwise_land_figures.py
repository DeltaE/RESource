"""Annex A figures: stepwise land-exclusion maps per country (solar above, wind below).

Takes the RESource run visuals ``vis/WesternBalkanRegions/<code>/<run>/<tech>/lands/
stepwise_land_availability_plot_<tech>.png`` unchanged, stacks solar over wind and
downsamples to 3000 px wide for the manuscript.

Usage: uv run python notebooks/studies_WB6/scripts/wb6_stepwise_land_figures.py OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
RUN = "VRElow_2025_20261210"
CODES = ("AL", "BA", "XK", "ME", "MK", "RS")
WIDTH = 3000


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, code in enumerate(CODES, start=1):
        parts = []
        for tech in ("solar", "wind"):
            p = (
                ROOT
                / f"vis/WesternBalkanRegions/{code}/{RUN}/{tech}/lands/stepwise_land_availability_plot_{tech}.png"
            )
            im = Image.open(p).convert("RGB")
            parts.append(im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS))
        out = Image.new("RGB", (WIDTH, sum(p.height for p in parts) + 40), "white")
        out.paste(parts[0], (0, 0))
        out.paste(parts[1], (0, parts[0].height + 40))
        f = out_dir / f"WB6_capacity_and_profiles_2025_FigureA{i}_Stepwise_land_{code}.png"
        out.quantize(256, dither=Image.Dither.NONE).save(
            f, optimize=True
        )  # flat-colour maps: keeps files < 2 MB
        print(f)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
