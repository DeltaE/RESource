"""Compare built plants with a RESource store: does the model agree with reality?

Inputs are the store's ``cells`` (polygons) and installations read by
:mod:`RESource.audit.installations`. Each plant is assigned to the cell holding its
representative point. Three questions are answered per technology:

1. **Built where we exclude.** Share of plants (and capacity) in cells with zero
   potential capacity. A high share means the exclusion rules are stricter than practice
   (or the plant pre-dates them); each case is listed for review, not auto-corrected.
2. **Built where we rank well.** Percentile of the plant's cell in the regional LCOE
   ranking (0 = cheapest eligible cell). Developers do not optimise LCOE alone, so this
   is a plausibility check, not a test with a pass mark.
3. **Density.** Observed MW per km² of footprint where a source gives both capacity and
   area, set against the capacity density used by the run. Only plants with both values
   enter; their count is reported.

Usage::

    uv run python -m RESource.audit.validation STORE.h5 --sources sources.yaml --out DIR

``sources.yaml`` holds a list of :class:`~RESource.audit.installations.SourceSpec`
mappings. The store is read only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from RESource.audit import installations as inst

TECHS = ("wind", "solar")


def assign_cells(plants: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add a ``cell`` column (store cell index, or NA outside every cell)."""
    pts = gpd.GeoDataFrame(
        plants.drop(columns="geometry"),
        geometry=plants.geometry.representative_point(),
        crs=plants.crs,
    ).to_crs(cells.crs)
    cell_name = cells.index.name or "cell"
    c = cells[["geometry"]].reset_index(names=cell_name)
    j = gpd.sjoin(pts, c, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out = plants.copy()
    out["cell"] = j[cell_name].reindex(plants.index)
    return out


def lcoe_percentile(cells: pd.DataFrame, tech: str) -> pd.Series:
    """Rank (0 cheapest .. 1 dearest) of ``lcoe_<tech>`` among eligible cells."""
    col = f"lcoe_{tech}"
    if col not in cells:
        return pd.Series(np.nan, index=cells.index)
    eligible = cells.get(f"potential_capacity_{tech}", pd.Series(0, index=cells.index)) > 0
    v = cells[col].where(eligible)
    return v.rank(pct=True, method="average")


def plant_table(plants: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Per plant: its cell, eligibility, cell LCOE and LCOE percentile."""
    p = assign_cells(plants, cells)
    p["in_region"] = p["cell"].notna()
    p["eligible"] = pd.NA
    p["cell_lcoe"] = np.nan
    p["lcoe_percentile"] = np.nan
    for tech in TECHS:
        m = (p["technology"] == tech) & p["in_region"]
        if not m.any():
            continue
        cap = cells.get(f"potential_capacity_{tech}")
        if cap is not None:
            p.loc[m, "eligible"] = (cap.reindex(p.loc[m, "cell"]).to_numpy() > 0).tolist()
        if f"lcoe_{tech}" in cells:
            p.loc[m, "cell_lcoe"] = cells[f"lcoe_{tech}"].reindex(p.loc[m, "cell"]).to_numpy()
        p.loc[m, "lcoe_percentile"] = (
            lcoe_percentile(cells, tech).reindex(p.loc[m, "cell"]).to_numpy()
        )
    return p


def summary(table: pd.DataFrame, top_share: float = 0.25) -> pd.DataFrame:
    """One row per (source, technology): counts, exclusion hits, ranking, density."""
    rows = []
    for (src, tech), g in table.groupby(["source", "technology"], dropna=False):
        g_in = g[g["in_region"]]
        cap = g_in["capacity_mw"]
        excl = g_in["eligible"].eq(False)
        both = g_in["capacity_mw"].notna() & g_in["area_m2"].gt(0)
        dens = g_in.loc[both, "capacity_mw"] / (g_in.loc[both, "area_m2"] / 1e6)
        rows.append(
            {
                "source": src,
                "technology": tech,
                "n_plants": int(len(g)),
                "n_in_region": int(len(g_in)),
                "capacity_mw_known": float(cap.sum()) if cap.notna().any() else np.nan,
                "n_in_excluded_cells": int(excl.sum()),
                "share_in_excluded_cells": float(excl.mean()) if len(g_in) else np.nan,
                "capacity_mw_in_excluded_cells": float(cap[excl].sum())
                if cap.notna().any()
                else np.nan,
                "median_lcoe_percentile": float(g_in["lcoe_percentile"].median()),
                f"share_in_cheapest_{int(top_share * 100)}pct": float(
                    (g_in["lcoe_percentile"] <= top_share).mean()
                )
                if g_in["lcoe_percentile"].notna().any()
                else np.nan,
                "n_density_samples": int(both.sum()),
                "observed_mw_per_km2_median": float(dens.median()) if len(dens) else np.nan,
                "observed_mw_per_km2_p10": float(dens.quantile(0.1)) if len(dens) else np.nan,
                "observed_mw_per_km2_p90": float(dens.quantile(0.9)) if len(dens) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def cell_footprint(table: gpd.GeoDataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Per cell and technology: built count, capacity and footprint against the model.

    ``built_vs_potential`` above 1 means more is already built than the model says fits.
    """
    t = table[table["in_region"]]
    agg = (
        t.groupby(["cell", "technology"])
        .agg(
            n_built=("source_id", "size"),
            built_mw=("capacity_mw", "sum"),
            built_m2=("area_m2", "sum"),
        )
        .reset_index()
    )
    pot = []
    for _, r in agg.iterrows():
        pot.append(
            cells.get(f"potential_capacity_{r['technology']}", pd.Series(dtype=float)).get(
                r["cell"], np.nan
            )
        )
    agg["potential_mw"] = pot
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["built_vs_potential"] = agg["built_mw"] / agg["potential_mw"]
    return agg


def farm_density(
    turbines: gpd.GeoDataFrame,
    register: gpd.GeoDataFrame,
    crs: str,
    max_km: float = 15.0,
) -> pd.DataFrame:
    """Observed wind capacity density per registered farm.

    ``turbines``: detected turbine points (e.g. GRW). ``register``: one point per farm
    with ``source_id`` (name), ``capacity_mw`` and optionally ``n_units``. Each turbine
    goes to the nearest farm within ``max_km`` (an analyst threshold). Two footprints:

    * ``hull``: convex hull of the farm's turbines;
    * ``hull_buffered``: that hull buffered by half the farm's median nearest-neighbour
      turbine spacing, so edge turbines get their share of land. Derived from the data,
      no assumed rotor diameter.

    Farms with fewer than 3 matched turbines have no hull and get NaN densities.
    """
    t = turbines.to_crs(crs)
    r = register.to_crs(crs)[
        [c for c in ("source_id", "capacity_mw", "n_units", "geometry") if c in register]
    ]
    j = gpd.sjoin_nearest(t[["geometry"]], r, max_distance=max_km * 1000, distance_col="d_m")
    j = j[~j.index.duplicated()]
    rows = []
    for _, f in r.iterrows():
        pts = j[j["source_id"] == f["source_id"]]
        n = len(pts)
        row = {
            "farm": f["source_id"],
            "capacity_mw": f["capacity_mw"],
            "n_units_register": f.get("n_units", np.nan),
            "n_detected": n,
            "max_match_km": pts["d_m"].max() / 1000 if n else np.nan,
        }
        if n >= 3:
            mp = pts.geometry.union_all()
            hull = mp.convex_hull
            xy = np.column_stack([pts.geometry.x, pts.geometry.y])
            d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            spacing = float(np.median(d.min(axis=1)))
            row.update(
                {
                    "median_spacing_m": spacing,
                    "hull_km2": hull.area / 1e6,
                    "hull_buffered_km2": hull.buffer(spacing / 2).area / 1e6,
                }
            )
            row["mw_per_km2_hull"] = f["capacity_mw"] / row["hull_km2"]
            row["mw_per_km2_hull_buffered"] = f["capacity_mw"] / row["hull_buffered_km2"]
            row["mw_per_detected_turbine"] = f["capacity_mw"] / n
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["n_turbines_unmatched"] = int(len(t) - len(j))
    return out


def run(store: Path, specs: list, out_dir: Path) -> dict[str, Path]:
    from RESource.grid_routing import read_store

    cells, _ = read_store(store)
    plants = inst.load_all(specs)
    table = plant_table(plants, cells)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "plants": out_dir / "validation_plants.gpkg",
        "summary": out_dir / "validation_summary.csv",
        "cells": out_dir / "validation_cells.csv",
        "meta": out_dir / "validation_meta.json",
    }
    table.assign(eligible=table["eligible"].astype("string")).to_file(
        paths["plants"], driver="GPKG"
    )
    summary(table).to_csv(paths["summary"], index=False)
    cell_footprint(table, cells).to_csv(paths["cells"], index=False)
    paths["meta"].write_text(
        json.dumps(
            {
                "store": str(store),
                "sources": [s if isinstance(s, dict) else s.__dict__ for s in specs],
                "n_plants": int(len(table)),
                "note": "Plants are evidence for review; nothing in the store is changed.",
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--sources", type=Path, required=True, help="YAML list of source specs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    specs = yaml.safe_load(a.sources.read_text(encoding="utf-8"))
    if isinstance(specs, dict):
        specs = specs.get("installations", [])
    for k, p in run(a.store, specs, a.out).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()
