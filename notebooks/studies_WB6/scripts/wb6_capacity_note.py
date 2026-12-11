"""WB6 capacity note: country solar/wind capacities, wind cost-band clusters and CF profiles.

Method (from the 2026-04-12 WB6 RESource deck, slides 33-38, and
notebooks/studies_WB6/publication_plots.ipynb):

1. Read the per-country cell tables and hourly cell CF profiles from the
   VRElow_<YEAR>_<DATESTAMP> stores (no LCOE threshold, no haircut applied there).
2. Land-use competition: in cells with developable land for both technologies,
   solar keeps SOLAR_SHARE and wind keeps WIND_SHARE of its technical capacity.
3. Country haircut (deck slide 38) on the result.
4. LCOE threshold per technology (provisional, publication-notebook values).
5. Solar: one cluster per country. Wind: per country, up to N_WIND_CLUSTERS cost bands of
   whole ERA5 cells with near-equal capacity (see ``wind_bands``); every band holds at least
   MIN_MW_PER_CLUSTER, the smallest block treated as a viable investment option.
6. Cluster CF profile = capacity-weighted mean of cell profiles (final capacity as weight).

Usage: uv run python notebooks/studies_WB6/scripts/wb6_capacity_note.py [--year 2025] [--write-store]

Writes notebooks/studies_WB6/outputs/capacity_note/<year>_<stamp>/ (git-ignored; results/
holds workflow outputs only).

--write-store also writes the clusters and their hourly profiles into each regional
store under ``clusters/<tech>`` and ``timeseries/clusters/<tech>``, the keys the
RESource dash reads, and records the method under ``_meta``. The pipeline's own
``cells`` table is not changed.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from RESource.cost_bands import capacity_bands
from RESource.study import study_outputs_dir

ROOT = Path(__file__).resolve().parents[3]
RUN_ID, DATESTAMP = "VRElow", "20261210"
COUNTRIES = {
    "AL": "Albania",
    "BA": "Bosnia and Herzegovina",
    "XK": "Kosovo",
    "ME": "Montenegro",
    "MK": "North Macedonia",
    "RS": "Serbia",
}
SOLAR_SHARE, WIND_SHARE = 0.40, 0.60  # deck slide 33
LOW_CF = 0.10  # per-unit; hours below this count as low-output hours (firming need indicator)
HAIRCUT = {  # deck slide 38: (solar, wind)
    "RS": (0.70, 0.55),
    "BA": (0.70, 0.60),
    "ME": (0.70, 0.65),
    "XK": (0.65, 0.50),
    "MK": (0.80, 0.70),
    "AL": (0.70, 0.60),
}
LCOE_MAX = {"solar": 100.0, "wind": 130.0}  # USD/MWh, provisional
N_WIND_CLUSTERS = 5  # most wind cost bands per country
# Analyst's assumption (2026-12-11): a wind cluster below 100 MW is not a viable investment
# block for the downstream capacity-expansion model, so no band may be smaller. Not taken
# from the literature; see the sensitivity script wb6_min_mw_sensitivity.py.
MIN_MW_PER_CLUSTER = 100.0


def store_path(code: str, year: int) -> Path:
    run = ROOT / f"results/WesternBalkanRegions/{code}/{RUN_ID}_{year}_{DATESTAMP}"
    return next(run.glob("resources_*.h5"))


def load(code: str, year: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    with warnings.catch_warnings(), pd.HDFStore(store_path(code, year), "r") as s:
        warnings.simplefilter("ignore")
        cells = s["cells"]
        ts = {t: s[f"timeseries/{t}"] for t in ("solar", "wind")}
    return cells, ts


def n_era5(df: pd.DataFrame) -> int:
    """Number of unique ERA5 grid cells; table rows are cell pieces cut by municipality borders."""
    return int(df[["x", "y"]].drop_duplicates().shape[0])


def wind_bands(w: pd.DataFrame, cap: pd.Series) -> pd.Series:
    """Cost band (1 = cheapest) of each cell piece in one country's wind cells; <NA> if none.

    Table rows are pieces of ERA5 cells cut by municipality borders; all pieces of one
    ERA5 cell share one weather profile, so the unit of banding is the whole ERA5 cell
    (x, y): capacity summed, screening LCOE capacity-weighted. The cells are sorted by
    LCOE and the country's cumulative capacity is cut into
    k = min(N_WIND_CLUSTERS, floor(total_MW / MIN_MW_PER_CLUSTER)) bands of near-equal
    capacity; a band below MIN_MW_PER_CLUSTER is merged into the neighbouring band of
    closer cost. A country with less than MIN_MW_PER_CLUSTER in total gets no wind band
    (<NA>). Rule: ``RESource.cost_bands.capacity_bands``.
    """
    return capacity_bands(
        w.lcoe_wind,
        cap,
        min_capacity=MIN_MW_PER_CLUSTER,
        max_bands=N_WIND_CLUSTERS,
        units=pd.Series(list(zip(w.x, w.y, strict=True)), index=w.index),
    )


def build(code: str, year: int):
    cells, ts = load(code, year)
    c = cells[
        [
            "Municipality",
            "potential_capacity_solar",
            "potential_capacity_wind",
            "lcoe_solar",
            "lcoe_wind",
            "x",
            "y",
        ]
    ].copy()
    tech_cap = c[["potential_capacity_solar", "potential_capacity_wind"]].sum()
    shared = (c.potential_capacity_solar > 0) & (c.potential_capacity_wind > 0)
    hs, hw = HAIRCUT[code]
    c["cap_solar"] = c.potential_capacity_solar * np.where(shared, SOLAR_SHARE, 1.0) * hs
    c["cap_wind"] = c.potential_capacity_wind * np.where(shared, WIND_SHARE, 1.0) * hw
    steps = {
        "technical_MW": tech_cap.to_dict(),
        "shared_cells": n_era5(c[shared]),
        "cells": n_era5(c),
        "after_competition_MW": {
            "solar": float((c.potential_capacity_solar * np.where(shared, SOLAR_SHARE, 1)).sum()),
            "wind": float((c.potential_capacity_wind * np.where(shared, WIND_SHARE, 1)).sum()),
        },
        "after_haircut_MW": {"solar": float(c.cap_solar.sum()), "wind": float(c.cap_wind.sum())},
    }

    rows, profiles = [], {}
    s = c[(c.lcoe_solar <= LCOE_MAX["solar"]) & (c.cap_solar > 0)]
    w = c[(c.lcoe_wind <= LCOE_MAX["wind"]) & (c.cap_wind > 0)]
    groups = [("solar", 1, s)]
    steps["wind_not_viable_MW"] = 0.0
    if len(w):
        band = wind_bands(w, w.cap_wind)
        steps["wind_not_viable_MW"] = float(w.cap_wind[band.isna()].sum())
        w, band = w[band.notna()], band[band.notna()]
        groups += [("wind", int(n), w[band == n]) for n in sorted(band.unique())]
    for tech, n, g in groups:
        cap = g[f"cap_{tech}"]
        prof = ts[tech][g.index].mul(cap, axis=1).sum(axis=1) / cap.sum()
        name = f"{code}_{tech}_{n}"
        profiles[name] = prof
        steps.setdefault("members", {})[name] = list(g.index)
        rows.append(
            {
                "country": COUNTRIES[code],
                "code": code,
                "technology": tech,
                "cluster": n,
                "id": name,
                "capacity_MW": cap.sum(),
                "n_cells": n_era5(g),
                "lcoe_USD_per_MWh": float(np.average(g[f"lcoe_{tech}"], weights=cap)),
                "CF_mean": float(prof.mean()),
                "CF_p50": float(prof.quantile(0.50)),
                "CF_p95": float(prof.quantile(0.95)),
                "low_CF_hours_pct": float((prof < LOW_CF).mean() * 100),
                "municipalities": ", ".join(sorted(g.Municipality.unique())),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(profiles), steps


def write_store(
    code: str, year: int, table: pd.DataFrame, profiles: pd.DataFrame, steps: dict
) -> None:
    """Write the study clusters where the dash reads them: clusters/<tech>, timeseries/clusters/<tech>."""
    from RESource.hdf5_handler import DataHandler

    h = DataHandler(store_path(code, year), show_structure=False)
    cells = h.from_store("cells")
    for tech in ("solar", "wind"):
        t = table[(table.code == code) & (table.technology == tech)].set_index("id")
        if t.empty:
            continue
        geoms = [cells.loc[steps["members"][cid]].geometry.union_all() for cid in t.index]
        gdf = gpd.GeoDataFrame(
            {
                "Region": COUNTRIES[code],
                "Cluster_No": t["cluster"].astype(int),
                "Rank": t["cluster"].astype(int),
                "potential_capacity": t["capacity_MW"],
                "lcoe": t["lcoe_USD_per_MWh"],
                "CF_mean": t["CF_mean"],
                "CF_p95": t["CF_p95"],
                "n_cells": t["n_cells"].astype(int),
                "municipalities": t["municipalities"],
            },
            geometry=geoms,
            crs=cells.crs,
            index=t.index.astype(str),
        )
        h.to_store(gdf, f"clusters/{tech}", force_update=True)
        h.to_store(profiles[list(t.index)], f"timeseries/clusters/{tech}", force_update=True)
    h.set_metadata(
        {
            "clusters_source": "notebooks/studies_WB6/scripts/wb6_capacity_note.py --write-store",
            "clusters_method": json.dumps(
                {
                    "solar_share": SOLAR_SHARE,
                    "wind_share": WIND_SHARE,
                    "haircut": HAIRCUT[code],
                    "lcoe_max": LCOE_MAX,
                    "n_wind_clusters": N_WIND_CLUSTERS,
                    "min_cluster_MW": MIN_MW_PER_CLUSTER,
                    "note": "potential_capacity in clusters/<tech> is after land-use sharing, country haircut and "
                    "LCOE threshold; cells.potential_capacity_<tech> stays the technical potential. Wind bands "
                    "have near-equal capacity and at least min_cluster_MW each.",
                }
            ),
            "clusters_written_at": datetime.now().isoformat(timespec="seconds"),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument(
        "--write-store",
        action="store_true",
        help="also write clusters into the regional stores for the dash",
    )
    args = ap.parse_args()
    year = args.year
    out = (
        study_outputs_dir(ROOT, "studies_WB6")
        / "capacity_note"
        / f"{year}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    (out / "timeseries").mkdir(parents=True)
    tables, steps = [], {}
    for code in COUNTRIES:
        t, p, st = build(code, year)
        tables.append(t)
        steps[code] = st
        p.index.name = "time"
        p.to_csv(out / "timeseries" / f"WB6_{code}_{year}_CF_profiles.csv", float_format="%.5f")
        if args.write_store:
            write_store(code, year, t, p, st)
            print(
                f"{code}: clusters and profiles written to {store_path(code, year).relative_to(ROOT)}"
            )
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / f"WB6_{year}_capacity_clusters.csv", index=False)
    meta = {
        "year": year,
        "run": f"{RUN_ID}_{year}_{DATESTAMP}",
        "solar_share": SOLAR_SHARE,
        "wind_share": WIND_SHARE,
        "haircut": HAIRCUT,
        "lcoe_max": LCOE_MAX,
        "n_wind_clusters": N_WIND_CLUSTERS,
        "min_cluster_MW": MIN_MW_PER_CLUSTER,
        "steps": steps,
    }
    (out / "method_and_steps.json").write_text(json.dumps(meta, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(table.drop(columns="municipalities").round(3).to_string())
    print("Output:", out)


if __name__ == "__main__":
    main()
