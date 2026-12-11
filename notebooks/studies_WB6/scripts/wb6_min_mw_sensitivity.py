"""Sensitivity of the WB6 wind cost bands to MIN_MW_PER_CLUSTER (50, 100, 200 MW).

Reuses ``build`` from wb6_capacity_note.py unchanged; only the minimum capacity of a wind
band is varied (the study setting, 100 MW, is an analyst's assumption of the smallest
viable investment block). Per country and setting it reports the number of bands, the
smallest band (MW and unique ERA5 cells), the LCOE and mean-CF span across bands, and how
well each band profile represents its member cells (capacity-weighted mean Pearson
correlation of member cell-piece hourly CF with the band profile). It also gives the
country's capacity-weighted wind LCOE and mean CF (the value a single country-wide cluster
would have), the cheapest band's capacity and the share of capacity in the two cheapest
bands. Wind capacity only changes with the setting if a country's total falls below the
minimum (no viable band); ``wind_not_viable_MW`` reports that.

Usage: uv run python notebooks/studies_WB6/scripts/wb6_min_mw_sensitivity.py [--year 2025]
Writes notebooks/studies_WB6/outputs/capacity_note/min_mw_sensitivity_<year>_<stamp>/.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb6_capacity_note as note  # noqa: E402

from RESource.study import study_outputs_dir  # noqa: E402

SETTINGS = (50.0, 100.0, 200.0)  # MW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    year = ap.parse_args().year
    rows = []
    for code in note.COUNTRIES:
        _, ts = note.load(code, year)
        wind_ts = ts["wind"]
        for m in SETTINGS:
            note.MIN_MW_PER_CLUSTER = m
            table, prof, steps = note.build(code, year)
            w = table[table.technology == "wind"]
            if w.empty:
                rows.append(
                    {
                        "code": code,
                        "min_cluster_MW": m,
                        "k": 0,
                        "wind_not_viable_MW": steps["wind_not_viable_MW"],
                    }
                )
                continue
            rep = []
            for cid in w.id:
                members = steps["members"][cid]
                r = wind_ts[members].corrwith(prof[cid])
                cap = w.set_index("id").loc[cid, "capacity_MW"]
                rep.append((r.mean(), r.min(), cap))
            caps = [c for *_, c in rep]
            by_cost = w.sort_values("lcoe_USD_per_MWh")
            cap_total = w.capacity_MW.sum()
            rows.append(
                {
                    "code": code,
                    "min_cluster_MW": m,
                    "k": len(w),
                    "eligible_ERA5_cells": int(w.n_cells.sum()),
                    "smallest_band_MW": w.capacity_MW.min(),
                    "smallest_band_cells": int(w.n_cells.min()),
                    "wind_GW": w.capacity_MW.sum() / 1e3,
                    "wind_not_viable_MW": steps["wind_not_viable_MW"],
                    "lcoe_band_min": w.lcoe_USD_per_MWh.min(),
                    "lcoe_band_max": w.lcoe_USD_per_MWh.max(),
                    "CF_band_min": w.CF_mean.min(),
                    "CF_band_max": w.CF_mean.max(),
                    "lcoe_country_wavg": (w.lcoe_USD_per_MWh * w.capacity_MW).sum() / cap_total,
                    "CF_country_wavg": (w.CF_mean * w.capacity_MW).sum() / cap_total,
                    "cheapest_band_MW": by_cost.capacity_MW.iloc[0],
                    "cheapest_two_bands_share": by_cost.capacity_MW.iloc[:2].sum() / cap_total,
                    "mean_r_member_vs_band": sum(a * c for a, _, c in rep) / sum(caps),
                    "min_r_member_vs_band": min(b for _, b, _ in rep),
                }
            )
    df = pd.DataFrame(rows)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out = (
        study_outputs_dir(note.ROOT, "studies_WB6")
        / "capacity_note"
        / f"min_mw_sensitivity_{year}_{stamp}"
    )
    out.mkdir(parents=True)
    df.to_csv(out / f"WB6_{year}_min_mw_sensitivity.csv", index=False)
    pd.set_option("display.width", 240)
    print(df.round(3).to_string(index=False))
    print("Output:", out)


if __name__ == "__main__":
    main()
