"""Site check: what the model says about the ERA5 cells that host real wind and solar plants.

For each plant in SITES the nearest cell centre is found in the country's store, and the
cell's wind/solar LCOE, mean CF, GWA wind speed, land availability and study cluster are
written to a CSV. Coordinates tagged "src" come from the cited source (see the
Literature Verification file); those tagged "town" are approximate town centres
(about +-0.1 deg, from general knowledge), good enough to pick a 0.25 deg cell but not
a plant location.

Usage: uv run python notebooks/studies_WB6/scripts/wb6_site_check.py NOTE_OUTPUT_DIR OUT_CSV
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from wb6_capacity_note import load  # noqa: E402

# code, name, tech, MW, lat, lon, coord_source, reported CF (fraction) or None, ref
SITES = [
    ("RS", "Cibuk 1 (Kovin)", "wind", 158, 44.83, 20.95, "town", 0.32, "[14]"),
    ("RS", "Krivaca (Golubac)", "wind", 105.6, 44.65, 21.63, "town", 0.335, "[15]"),
    ("RS", "Kovacica", "wind", 104.5, 45.11, 20.62, "town", None, "[40]"),
    ("RS", "Kosava I (Vrsac)", "wind", 69, 45.12, 21.30, "town", None, "[40]"),
    ("RS", "Alibunar", "wind", 42, 45.08, 20.97, "town", None, "[40]"),
    ("BA", "Mesihovina (Tomislavgrad)", "wind", 50.6, 43.72, 17.23, "town", 0.365, "[17]"),
    ("BA", "Podvelezje (Mostar)", "wind", 48, 43.30, 17.90, "town", 0.29, "[19]"),
    ("BA", "Jelovaca (Tomislavgrad)", "wind", 36, 43.70, 17.30, "town", 0.36, "[19]"),
    ("BA", "Ivovik (Livno)", "wind", 84, 43.75, 17.10, "town", None, "[18]"),
    ("ME", "Krnovo (Niksic)", "wind", 72, 42.884, 19.097, "src", 0.317, "[21][43]"),
    ("ME", "Mozura (Bar/Ulcinj)", "wind", 46, 41.992, 19.170, "src", 0.278, "[23][43]"),
    ("ME", "Gvozd (Niksic)", "wind", 54.6, 42.87, 19.25, "src", 0.314, "[22][43]"),
    ("MK", "Bogdanci", "wind", 36.8, 41.20, 22.57, "town", 0.31, "[25]"),
    ("MK", "Bogoslovec (Sveti Nikole)", "wind", 36, 41.87, 21.94, "town", None, "[24b]"),
    ("MK", "Dren (Demir Kapija)", "wind", 44, 41.41, 22.24, "town", None, "[24]"),
    ("XK", "Bajgora/Selac (Mitrovica)", "wind", 105, 42.9706, 21.0147, "src", None, "[28][44]"),
    ("XK", "Kitka (Kamenica)", "wind", 32.4, 42.6558, 21.6664, "src", None, "[26][44]"),
    ("XK", "Zatriq (Rahovec)", "wind", 70, 42.40, 20.65, "town", 0.302, "[26]"),
    ("AL", "Spille (Rrogozhine, planned 2028)", "wind", 72.6, 41.08, 19.67, "town", None, "[27]"),
    ("AL", "Karavasta (Fier)", "solar", 140, 40.93, 19.49, "town", None, "[32]"),
    ("BA", "Bileca EFT", "solar", 60, 42.87, 18.43, "town", 0.19, "[33]"),
    ("BA", "Stolac (construction)", "solar", 125, 43.08, 17.96, "town", 0.183, "[34]"),
    ("MK", "Novaci", "solar", 55, 41.04, 21.46, "town", 0.176, "[35]"),
    ("MK", "Oslomej 1 (Kicevo)", "solar", 10, 41.55, 20.98, "town", 0.171, "[36]"),
    ("RS", "Ada (Utrine)", "solar", 27, 45.80, 20.13, "town", 0.14, "[38]"),
]


def main(note_dir: Path, out_csv: Path) -> None:
    meta = json.load(open(note_dir / "method_and_steps.json"))
    year = meta["year"]
    cells_by, members_by = {}, {}
    rows = []
    for code, name, tech, mw, lat, lon, csrc, cf_rep, ref in SITES:
        if code not in cells_by:
            cells_by[code], _ = load(code, year)
            members_by[code] = {
                (cell, cid.split("_")[1]): cid
                for cid, cells in meta["steps"][code]["members"].items()
                for cell in cells
            }  # a cell can sit in one solar and one wind cluster
        c = cells_by[code]
        d = np.hypot(c["x"] - lon, c["y"] - lat)
        i = d.idxmin()
        r = c.loc[i]
        cl = members_by[code].get((i, tech))
        lcoe = r[f"lcoe_{tech}"]
        status = cl or (
            "no developable land"
            if r[f"potential_capacity_{tech}"] <= 0
            else f"above threshold ({meta['lcoe_max'][tech]:.0f})"
            if lcoe <= 9e5
            else "no LCOE"
        )
        rows.append(
            {
                "country": code,
                "plant": name,
                "technology": tech,
                "plant_MW": mw,
                "coord_source": csrc,
                "ref": ref,
                "cell": i,
                "cell_lon": round(float(r["x"]), 3),
                "cell_lat": round(float(r["y"]), 3),
                "dist_deg": round(float(d.min()), 3),
                "cluster": status,
                "cell_lcoe_USD_per_MWh": round(float(lcoe), 1) if lcoe < 9e5 else np.nan,
                "cell_CF_mean": round(float(r[f"{tech}_CF_mean"]), 3),
                "reported_CF": cf_rep,
                "cell_windspeed_gwa_ms": round(float(r["windspeed_gwa"]), 1)
                if tech == "wind"
                else np.nan,
                "cell_land_availability": round(float(r[f"LandAvailability_ERA5_{tech}"]), 3),
                "cell_capacity_MW": round(float(r[f"potential_capacity_{tech}"]), 0),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["ref", "cell", "cell_lon", "cell_lat"]).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
