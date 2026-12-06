"""Build every table quoted in manuscript v2 (Energy 360).

Reads results/Bangladesh/BD-0{1..8}/<run>/resources_*.h5 (read-only) and writes CSVs to
studies/2026-BGD/manuscripts/2026-12-05_v2/.

Run from the repository root:
    uv run python studies/2026-BGD/scripts/build_v2_tables.py

Environment
- BGD_RUN         headline run tag (default baseline_2024_20261205).
- BGD_SENS_RUNS   comma-separated run tags for the weather-year sensitivity table
                  (default baseline_2024_20261205,baseline_2020_20261205,baseline_2015_20261205).

Wind capacity in the 20261205 runs is CF-filtered by the run itself (config CF_low = 0.15,
apply_CF_filter: true). The store keeps the unfiltered land-based capacity in
`potential_capacity_wind_unfiltered`; both are exported (`capacity_MW` = stored/filtered,
`capacity_unfiltered_MW`).

Conventions
- Capacity in MW (HDF `units` table: potential_capacity = MW); areas in km2.
- Mean CF = capacity-weighted mean of the hourly series over the stored hours (8784 in 2024 and 2020, 8760 in 2015).
- Annual energy = sum over cells of capacity x sum of hourly CF (MWh).
- Solar and wind share the same eligible land; their totals are alternatives, not additive.
- LCOE columns are exported as stored (store units table: USD/MWh) under `lcoe_model_units`;
  the manuscript does not report them (ATB US costs; lower bound, Section 4.5).
- Cluster availability is checked from the store keys and recorded in _Table_Cluster_Availability.csv.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
RUN = os.environ.get("BGD_RUN", "baseline_2024_20261205")
SENS_RUNS = os.environ.get(
    "BGD_SENS_RUNS", "baseline_2024_20261205,baseline_2020_20261205,baseline_2015_20261205"
).split(",")
CONFIG = ROOT / "config/BGD/base.yaml"
DENSITY_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)  # illustrative +/-25 % and +/-50 % around the configured density
OUT = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
REGIONS = [f"BD-0{i}" for i in range(1, 9)]
TECHS = ("solar", "wind")
UTM = "EPSG:32646"


def h5_path(region: str, run: str = RUN) -> Path:
    return ROOT / f"results/Bangladesh/{region}/{run}/resources_Bangladesh_{region}_{run}.h5"


def boundary_area_km2(wkt: str) -> float:
    import geopandas as gpd
    from shapely import wkt as swkt

    g = gpd.GeoSeries([swkt.loads(wkt)], crs="EPSG:4326").to_crs(UTM)
    return float(g.area.iloc[0] / 1e6)


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Return (length, end index) of the longest run of True values."""
    best = cur = 0
    end = -1
    for i, v in enumerate(mask):
        cur = cur + 1 if v else 0
        if cur > best:
            best, end = cur, i
    return best, end


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    region_rows, cell_rows, avail_rows, hourly_nat = [], [], [], {t: [] for t in TECHS}
    nat_cap = {t: 0.0 for t in TECHS}

    for region in REGIONS:
        with pd.HDFStore(h5_path(region), "r") as s:
            keys = set(s.keys())
            b = s["/boundary"]
            div = str(b["Division"].iloc[0])
            area_bnd = boundary_area_km2(str(b["geometry"].iloc[0]))
            cells = s["/cells"]
            has = {t: f"potential_capacity_{t}" in cells.columns and f"/timeseries/{t}" in keys for t in TECHS}
            avail_rows.append(
                {
                    "region": region,
                    "division": div,
                    "n_cells": len(cells),
                    "hdf_keys": ";".join(sorted(keys)),
                    "solar_outputs": has["solar"],
                    "wind_outputs": has["wind"],
                    "aggregated_capacity_table": "/aggregated/capacity" in keys,
                    "cluster_tables": any("cluster" in k.lower() for k in keys),
                }
            )
            agg = s["/aggregated/capacity"] if "/aggregated/capacity" in keys else None
            for t in TECHS:
                row = {"region": region, "division": div, "tech": t, "boundary_area_km2": area_bnd, "has_outputs": has[t]}
                if not has[t]:
                    region_rows.append(row)
                    continue
                ts = s[f"/timeseries/{t}"]
                cap = cells[f"potential_capacity_{t}"].astype(float)
                ts = ts[cap.index]  # align identifiers explicitly
                hours = len(ts)
                cf_cell_ts = ts.mean()
                energy_cell = cap * ts.sum()
                capu = (cells["potential_capacity_wind_unfiltered"].astype(float) if t == "wind" else cap)
                energy_u = capu * ts[capu.index].sum()
                captot = float(cap.sum())
                pos = cap[cap > 0]
                nat_cap[t] += captot
                hourly_nat[t].append(ts.mul(cap, axis=1).sum(axis=1))
                regional_cf_h = ts.mul(cap, axis=1).sum(axis=1) / captot if captot > 0 else None
                daily = regional_cf_h.resample("D").mean() if regional_cf_h is not None else None
                row.update(
                    {
                        "n_cells_total": len(cells),
                        "n_cells_with_capacity": int((cap > 0).sum()),
                        "geom_area_km2_cells": float(cells["geom_area_km2"].sum()),
                        "eligible_area_km2": float(cells[f"Developable_area_{t}"].sum()),
                        "eligible_share_pct": 100 * float(cells[f"Developable_area_{t}"].sum()) / float(cells["geom_area_km2"].sum()),
                        "capacity_MW": captot,
                        "capacity_density_MW_per_km2": captot / float(cells[f"Developable_area_{t}"].sum()) if captot > 0 else np.nan,
                        "hdf_aggregated_capacity_MW": float(agg[f"potential_capacity_{t}"].iloc[0]) if agg is not None else np.nan,
                        "hours": hours,
                        "mean_cf_capweighted": float(energy_cell.sum() / (captot * hours)) if captot > 0 else np.nan,
                        "mean_cf_cell_stored_capweighted": float((cells[f"{t}_CF_mean"] * cap).sum() / captot) if captot > 0 else np.nan,
                        "max_abs_diff_stored_vs_ts_cf": float((cells[f"{t}_CF_mean"] - cf_cell_ts).abs().max()),
                        "cf_min_cell": float(cf_cell_ts[pos.index].min()) if len(pos) else np.nan,
                        "cf_max_cell": float(cf_cell_ts[pos.index].max()) if len(pos) else np.nan,
                        "annual_energy_GWh": float(energy_cell.sum() / 1e3),
                        "daily_cf_p10": float(daily.quantile(0.10)) if daily is not None else np.nan,
                        "daily_cf_min": float(daily.min()) if daily is not None else np.nan,
                        "mean_grid_distance_km_capweighted": float(
                            np.average(cells.loc[pos.index, "nearest_distance"].fillna(np.nan).dropna(),
                                       weights=pos[cells.loc[pos.index, "nearest_distance"].notna()])
                        ) if len(pos) and cells.loc[pos.index, "nearest_distance"].notna().any() else np.nan,
                        "capacity_cf_ge_0p15_MW": float(cap[cf_cell_ts >= 0.15].sum()),
                        "capacity_unfiltered_MW": float(capu.sum()),
                        "n_cells_unfiltered": int((capu > 0).sum()),
                        "mean_cf_unfiltered": float(energy_u.sum() / (capu.sum() * hours)) if capu.sum() > 0 else np.nan,
                        "annual_energy_unfiltered_GWh": float(energy_u.sum() / 1e3),
                        "unfiltered_cf_ge_0p15_MW": float(capu[cf_cell_ts >= 0.15].sum()),
                        "cell_cf_min_unfiltered": float(cf_cell_ts[capu[capu > 0].index].min()) if (capu > 0).any() else np.nan,
                        "cell_cf_max_unfiltered": float(cf_cell_ts[capu[capu > 0].index].max()) if (capu > 0).any() else np.nan,
                        "config_CF_low": 0.15 if t == "wind" else np.nan,
                    }
                )
                region_rows.append(row)
                for cid in cells.index:
                    cell_rows.append(
                        {
                            "region": region,
                            "division": div,
                            "tech": t,
                            "cell": cid,
                            "x": cells.at[cid, "x"],
                            "y": cells.at[cid, "y"],
                            "eligible_area_km2": cells.at[cid, f"Developable_area_{t}"],
                            "capacity_MW": cap[cid],
                            "capacity_unfiltered_MW": capu[cid],
                            "annual_energy_unfiltered_MWh": energy_u[cid],
                            "cf_mean_ts": cf_cell_ts[cid],
                            "cf_mean_stored": cells.at[cid, f"{t}_CF_mean"],
                            "annual_energy_MWh": energy_cell[cid],
                            "grid_distance_km": cells.at[cid, "nearest_distance"],
                            "lcoe_model_units": cells.at[cid, f"lcoe_{t}"],
                            "windspeed_ERA5": cells.at[cid, "windspeed_ERA5"] if t == "wind" else np.nan,
                            "windspeed_gwa": cells.at[cid, "windspeed_gwa"] if t == "wind" else np.nan,
                            "CF_IEC3_gwa": cells.at[cid, "CF_IEC3"] if t == "wind" else np.nan,
                        }
                    )

    reg = pd.DataFrame(region_rows)
    cel = pd.DataFrame(cell_rows)
    reg.to_csv(OUT / f"{STEM}_Table_Regional.csv", index=False)
    cel.to_csv(OUT / f"{STEM}_Table_Cells.csv", index=False)
    pd.DataFrame(avail_rows).to_csv(OUT / f"{STEM}_Table_Coverage.csv", index=False)
    pd.DataFrame(
        [{"run": RUN, "cluster_tables_found": bool(any(r["cluster_tables"] for r in avail_rows)),
          "note": "Checked HDF5 keys of all eight stores. Cluster summaries not reported."}]
    ).to_csv(OUT / f"{STEM}_Table_Cluster_Availability.csv", index=False)

    # Supply curves by descending CF. Wind uses the unfiltered land-based capacity so the
    # curve shows cells on both sides of the 15 % floor; `sc_capacity_MW` is the basis.
    sc = []
    for t in TECHS:
        d = cel[(cel.tech == t) & (cel.capacity_unfiltered_MW > 0)].sort_values("cf_mean_ts", ascending=False).copy()
        d["sc_capacity_MW"] = d.capacity_unfiltered_MW
        d["passes_cf_floor"] = d.cf_mean_ts >= 0.15
        d["cum_capacity_MW"] = d.sc_capacity_MW.cumsum()
        d["cum_energy_GWh"] = d.annual_energy_unfiltered_MWh.cumsum() / 1e3
        d["cum_share_capacity"] = d.cum_capacity_MW / d.sc_capacity_MW.sum()
        d["rank_cf"] = range(1, len(d) + 1)
        sc.append(d)
    sc = pd.concat(sc)
    sc.to_csv(OUT / f"{STEM}_Table_SupplyCurve_CF.csv", index=False)

    # National totals over the divisions with outputs.
    nat = []
    for t in TECHS:
        r = reg[(reg.tech == t) & reg.has_outputs]
        H = pd.concat(hourly_nat[t], axis=1).sum(axis=1)
        cf_h = H / nat_cap[t]
        daily = cf_h.resample("D").mean()
        p10 = daily.quantile(0.10)
        dsc = sc[sc.tech == t]
        nat.append(
            {
                "tech": t,
                "n_divisions_with_outputs": int(len(r)),
                "divisions_missing": ";".join(reg[(reg.tech == t) & ~reg.has_outputs].division),
                "boundary_area_all8_km2": float(reg[reg.tech == t].boundary_area_km2.sum()),
                "boundary_area_covered_km2": float(r.boundary_area_km2.sum()),
                "geom_area_cells_covered_km2": float(r.geom_area_km2_cells.sum()),
                "eligible_area_km2": float(r.eligible_area_km2.sum()),
                "eligible_share_pct": 100 * float(r.eligible_area_km2.sum() / r.geom_area_km2_cells.sum()),
                "capacity_MW": float(r.capacity_MW.sum()),
                "annual_energy_GWh": float(r.annual_energy_GWh.sum()),
                "mean_cf_capweighted": float(r.annual_energy_GWh.sum() * 1e3 / (r.capacity_MW.sum() * int(r.hours.iloc[0]))),
                "capacity_unfiltered_MW": float(r.capacity_unfiltered_MW.sum()),
                "annual_energy_unfiltered_GWh": float(r.annual_energy_unfiltered_GWh.sum()),
                "mean_cf_unfiltered": float(r.annual_energy_unfiltered_GWh.sum() * 1e3 / (r.capacity_unfiltered_MW.sum() * int(r.hours.iloc[0]))),
                "n_cells_unfiltered": int(r.n_cells_unfiltered.sum()),
                "filtered_share_of_unfiltered_pct": 100 * float(r.capacity_MW.sum() / r.capacity_unfiltered_MW.sum()),
                "share_capacity_top2_divisions_pct": 100 * float(r.capacity_MW.nlargest(2).sum() / r.capacity_MW.sum()),
                "top2_divisions": ";".join(r.nlargest(2, "capacity_MW").division),
                "n_cells_with_capacity": int(r.n_cells_with_capacity.sum()),
                "capacity_cf_ge_0p15_MW": float(r.capacity_cf_ge_0p15_MW.sum()),
                "cell_cf_min": float(dsc.cf_mean_ts.min()),
                "cell_cf_max": float(dsc.cf_mean_ts.max()),
                "n_cells_top10pct": int(max(1, round(0.1 * len(dsc)))),
                "capacity_top10pct_cells_MW": float(dsc.head(max(1, round(0.1 * len(dsc)))).sc_capacity_MW.sum()),
                "capacity_top10pct_cells_pct": 100 * float(dsc.head(max(1, round(0.1 * len(dsc)))).sc_capacity_MW.sum() / dsc.sc_capacity_MW.sum()),
                "hourly_cf_max": float(cf_h.max()),
                "daily_cf_mean": float(daily.mean()),
                "daily_cf_p10": float(p10),
                "daily_cf_min": float(daily.min()),
                "longest_run_days_below_p10": longest_run((daily < p10).to_numpy())[0],
                "longest_run_start": str(daily.index[longest_run((daily < p10).to_numpy())[1] - longest_run((daily < p10).to_numpy())[0] + 1].date()),
                "longest_run_end": str(daily.index[longest_run((daily < p10).to_numpy())[1]].date()),
                "lowest_month": str(cf_h.resample("MS").mean().idxmin().strftime("%b")),
                "lowest_month_cf": float(cf_h.resample("MS").mean().min()),
                "highest_month": str(cf_h.resample("MS").mean().idxmax().strftime("%b")),
                "highest_month_cf": float(cf_h.resample("MS").mean().max()),
            }
        )
        cf_h.rename("cf").to_frame().to_csv(OUT / f"{STEM}_Table_Hourly_National_{t}.csv")
    natdf = pd.DataFrame(nat)
    # Wind-solar complementarity on the national capacity-weighted series (one year only).
    s_ = pd.read_csv(OUT / f"{STEM}_Table_Hourly_National_solar.csv", index_col=0, parse_dates=True).cf
    w_ = pd.read_csv(OUT / f"{STEM}_Table_Hourly_National_wind.csv", index_col=0, parse_dates=True).cf
    natdf["pearson_hourly_wind_solar"] = float(s_.corr(w_))
    natdf["pearson_daily_wind_solar"] = float(s_.resample("D").mean().corr(w_.resample("D").mean()))
    natdf["pearson_monthly_wind_solar"] = float(s_.resample("MS").mean().corr(w_.resample("MS").mean()))
    natdf.to_csv(OUT / f"{STEM}_Table_National.csv", index=False)

    monthly = pd.DataFrame({"solar_cf": s_.resample("MS").mean(), "wind_cf": w_.resample("MS").mean()})
    monthly.index = monthly.index.strftime("%Y-%m")
    monthly.to_csv(OUT / f"{STEM}_Table_Monthly_National.csv")
    build_density_sensitivity(reg)
    build_weather_year_sensitivity()
    build_exclusion_diagnostic(reg)
    build_hourly_shortlist()
    print(reg.round(3).to_string())
    print(natdf.T.to_string())
    print(monthly.round(3).to_string())


def _run_stats(run: str) -> list[dict]:
    """Per region x tech x basis stats for one run, plus national rows (region 'BGD')."""
    rows, nat = [], {}
    for region in REGIONS:
        with pd.HDFStore(h5_path(region, run), "r") as s:
            div = str(s["/boundary"]["Division"].iloc[0])
            cells = s["/cells"]
            for t in TECHS:
                ts = s[f"/timeseries/{t}"]
                bases = {"stored": f"potential_capacity_{t}"}
                if t == "wind":
                    bases["unfiltered"] = "potential_capacity_wind_unfiltered"
                for basis, col in bases.items():
                    cap = cells[col].astype(float)
                    x = ts[cap.index]
                    gen = x.mul(cap, axis=1).sum(axis=1)  # MW
                    key = (t, basis)
                    nat.setdefault(key, []).append((gen, float(cap.sum())))
                    captot = float(cap.sum())
                    daily = (gen / captot).resample("D").mean() if captot > 0 else None
                    rows.append({
                        "run": run, "year": int(ts.index[0].year), "region": region, "division": div,
                        "tech": t, "basis": basis, "hours": len(ts), "n_cells_with_capacity": int((cap > 0).sum()),
                        "capacity_MW": captot,
                        "mean_cf_capweighted": float(gen.sum() / (captot * len(ts))) if captot > 0 else np.nan,
                        "annual_energy_GWh": float(gen.sum() / 1e3),
                        "daily_cf_p10": float(daily.quantile(0.10)) if daily is not None else np.nan,
                    })
    year = rows[0]["year"]
    for (t, basis), parts in nat.items():
        gen = pd.concat([g for g, _ in parts], axis=1).sum(axis=1)
        captot = sum(c for _, c in parts)
        daily = (gen / captot).resample("D").mean()
        rows.append({
            "run": run, "year": year, "region": "BGD", "division": "National (8 divisions)", "tech": t,
            "basis": basis, "hours": len(gen), "n_cells_with_capacity": int(sum(r["n_cells_with_capacity"] for r in rows if r["tech"] == t and r["basis"] == basis and r["region"] != "BGD")),
            "capacity_MW": captot, "mean_cf_capweighted": float(gen.sum() / (captot * len(gen))),
            "annual_energy_GWh": float(gen.sum() / 1e3), "daily_cf_p10": float(daily.quantile(0.10)),
        })
    return rows


def build_weather_year_sensitivity() -> None:
    """_Table_WeatherYear_Sensitivity.csv: 2024 / 2020 / 2015 runs, per region, tech and basis."""
    df = pd.DataFrame([r for run in SENS_RUNS for r in _run_stats(run)])
    ref = df[df.run == SENS_RUNS[0]].set_index(["region", "tech", "basis"])
    for c in ("capacity_MW", "annual_energy_GWh"):
        base = df.set_index(["region", "tech", "basis"]).index.map(ref[c])
        df[f"{c}_pct_vs_{ref.year.iloc[0]}"] = 100 * (df[c].to_numpy() / np.asarray(base, float) - 1)
    df.to_csv(OUT / f"{STEM}_Table_WeatherYear_Sensitivity.csv", index=False)
    print(df[df.region == "BGD"].round(4).to_string())


def build_density_sensitivity(reg: pd.DataFrame) -> None:
    """_Table_CapacityDensity_Sensitivity.csv: capacity and energy scale linearly with density.

    The density factors are illustrative (no verified Bangladeshi density exists, Section 2.3).
    The wind CF filter acts on cell CF, so it is unaffected by density.
    """
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())["technology"]["resource_specs"]
    rows = []
    for t in TECHS:
        base_density = float(cfg[t]["landuse_intensity"])
        r = reg[reg.tech == t]
        bases = {"stored": ("capacity_MW", "annual_energy_GWh")}
        if t == "wind":
            bases["unfiltered"] = ("capacity_unfiltered_MW", "annual_energy_unfiltered_GWh")
        for basis, (ccol, ecol) in bases.items():
            for f in DENSITY_FACTORS:
                rows.append({"tech": t, "basis": basis, "density_factor": f,
                             "density_MW_per_km2": base_density * f,
                             "capacity_MW": f * float(r[ccol].sum()),
                             "annual_energy_GWh": f * float(r[ecol].sum()),
                             "run": RUN})
    pd.DataFrame(rows).to_csv(OUT / f"{STEM}_Table_CapacityDensity_Sensitivity.csv", index=False)


def build_exclusion_diagnostic(reg: pd.DataFrame) -> None:
    """_Table_Exclusion_Diagnostic.csv: per region, share of GAEZ pixels in each class and
    passing each configured rule (solar rules; wind rules are identical). Read-only on
    data/processed_data/GAEZ/<region>/. Pixel shares are unweighted counts inside the
    boundary; class labels are not verified against the GAEZ codebook."""
    import rasterio
    import yaml
    from rasterio.mask import mask
    from shapely import wkt as swkt

    cfg = yaml.safe_load(CONFIG.read_text())

    def find(d):
        if isinstance(d, dict):
            if "GAEZ" in d and isinstance(d["GAEZ"], dict) and "raster_types" in d["GAEZ"]:
                return d["GAEZ"]
            for v in d.values():
                g = find(v)
                if g is not None:
                    return g
        return None
    gaez = find(cfg)
    rows = []
    for region in REGIONS:
        b = pd.read_hdf(h5_path(region), "/boundary")
        geom = swkt.loads(str(b["geometry"].iloc[0]))
        for lay in gaez["raster_types"]:
            fp = ROOT / "data/processed_data/GAEZ" / region / lay["raster"]
            with rasterio.open(fp) as src:
                a, _ = mask(src, [geom], crop=True, filled=False)
            v = a.compressed()
            if "class_exclusion" in lay:
                rule, classes = "exclude", set(lay["class_exclusion"]["solar"])
                passing = ~np.isin(v, list(classes))
            else:
                rule, classes = "include", set(lay["class_inclusion"]["solar"])
                passing = np.isin(v, list(classes))
            u, n = np.unique(v, return_counts=True)
            rows.append({
                "region": region, "division": str(b["Division"].iloc[0]), "layer": lay["name"],
                "raster": lay["raster"], "rule": rule, "rule_classes": ";".join(map(str, sorted(classes))),
                "n_pixels": int(v.size), "pass_share_pct": 100 * float(passing.mean()),
                "class_shares_pct": ";".join(f"{int(k)}:{100 * c / v.size:.1f}" for k, c in zip(u, n)),
                "eligible_share_pct_solar": float(reg[(reg.region == region) & (reg.tech == "solar")].eligible_share_pct.iloc[0]),
            })
    pd.DataFrame(rows).to_csv(OUT / f"{STEM}_Table_Exclusion_Diagnostic.csv", index=False)


def build_hourly_shortlist() -> None:
    """Copy the national shortlist hourly metrics (weather_year/hourly_metrics.csv) into the version folder."""
    hm = pd.read_csv(ROOT / "studies/2026-BGD/weather_year/hourly_metrics.csv")
    hm.to_csv(OUT / f"{STEM}_Table_Hourly_WeatherYears.csv", index=False)


if __name__ == "__main__":
    main()
