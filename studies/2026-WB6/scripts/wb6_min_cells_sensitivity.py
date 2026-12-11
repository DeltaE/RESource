"""Sensitivity of the WB6 wind cost bands to MIN_CELLS_PER_CLUSTER (5, 10, 20).

Reuses ``build`` from wb6_capacity_note.py unchanged; only the minimum number of unique
ERA5 cells per band is varied. Per country and setting it reports the number of bands,
the smallest band (ERA5 cells), the LCOE and mean-CF span across bands, and how well each
band profile represents its member cells (capacity-weighted mean Pearson correlation of
member cell-piece hourly CF with the band profile). Total wind capacity does not depend
on the setting (the bands only partition the same cells) and is checked.

Usage: uv run python studies/2026-WB6/scripts/wb6_min_cells_sensitivity.py [--year 2025]
Writes results/Studies/WB6_capacity_note/min_cells_sensitivity_<year>_<stamp>/.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb6_capacity_note as note  # noqa: E402

SETTINGS = (5, 10, 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    year = ap.parse_args().year
    rows = []
    for code in note.COUNTRIES:
        _, ts = note.load(code, year)
        wind_ts = ts["wind"]
        for m in SETTINGS:
            note.MIN_CELLS_PER_CLUSTER = m
            table, prof, steps = note.build(code, year)
            w = table[table.technology == "wind"]
            if w.empty:
                rows.append({"code": code, "min_cells": m, "k": 0})
                continue
            rep = []
            for cid in w.id:
                members = steps["members"][cid]
                r = wind_ts[members].corrwith(prof[cid])
                cap = w.set_index("id").loc[cid, "capacity_MW"]
                rep.append((r.mean(), r.min(), cap))
            caps = [c for *_, c in rep]
            rows.append(
                {
                    "code": code,
                    "min_cells": m,
                    "k": len(w),
                    "eligible_ERA5_cells": int(w.n_cells.sum()),
                    "smallest_band_cells": int(w.n_cells.min()),
                    "wind_GW": w.capacity_MW.sum() / 1e3,
                    "lcoe_band_min": w.lcoe_USD_per_MWh.min(),
                    "lcoe_band_max": w.lcoe_USD_per_MWh.max(),
                    "CF_band_min": w.CF_mean.min(),
                    "CF_band_max": w.CF_mean.max(),
                    "mean_r_member_vs_band": sum(a * c for a, _, c in rep) / sum(caps),
                    "min_r_member_vs_band": min(b for _, b, _ in rep),
                }
            )
    df = pd.DataFrame(rows)
    out = ROOT_OUT(year)
    out.mkdir(parents=True)
    df.to_csv(out / f"WB6_{year}_min_cells_sensitivity.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
    print("Output:", out)


def ROOT_OUT(year: int) -> Path:  # noqa: N802
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    return note.ROOT / "results/Studies/WB6_capacity_note" / f"min_cells_sensitivity_{year}_{stamp}"


if __name__ == "__main__":
    main()
