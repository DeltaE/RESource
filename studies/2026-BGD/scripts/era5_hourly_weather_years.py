"""Hourly weather-year metrics for Bangladesh shortlist (step 2 of weather-year-selection).

Usage:
    uv run python studies/2026-BGD/scripts/era5_hourly_weather_years.py

Reads only existing cutouts data/downloaded_data/cutout/Bangladesh/BD-0N_YYYY.nc
(ERA5 hourly, 0.25 deg; the local years were prepared by RESource) and GADM 4.1 L1
regions data/processed_data/regions/gadm41_Bangladesh_L1_BD-0N.geojson.

Conversion (atlite, same settings as RESource timeseries.py and config/BGD/base.yaml):
  wind  : turbine Enercon_E82_3000kW (config turbines.atlite.1), add_cutout_windspeed=True
  solar : panel CSi, orientation latitude_optimal, tracking horizontal
Per-unit CF aggregated to each region with atlite's area-overlap indicator matrix
(land inside region polygon), divided by the overlap sum -> area-weighted regional
mean CF. National = region-area-weighted mean of the 8 regions. No bias correction
(GWA scaling used in the main pipeline is not applied here).
Time: cutout UTC stamps shifted +6 h to Bangladesh Standard Time (BST, UTC+6).

Metrics per year and aggregate (region or national):
  annual mean CF, JJAS (monsoon) and NDJF (dry, same calendar year) mean CF,
  P10 of daily mean CF, Pearson correlation of daily wind vs solar CF,
  drought: day with daily CF < 50 % of the pooled (all shortlisted years) mean
  daily CF; count of events lasting >= 3 consecutive days, total drought days,
  longest spell (days); compound days where wind and solar are both below threshold.
"""

from __future__ import annotations

from pathlib import Path

import atlite
import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CUT = ROOT / "data/downloaded_data/cutout/Bangladesh"
REG = ROOT / "data/processed_data/regions"
OUT = ROOT / "studies/2026-BGD/weather_year"
FIG = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2_Figure7_Weather_Years"
YEARS = [2000, 2001, 2011, 2015, 2020, 2023, 2024]
REGIONS = [f"BD-0{i}" for i in range(1, 9)]
TZ_OFFSET = pd.Timedelta(hours=6)
DROUGHT_FRAC, MIN_DAYS = 0.5, 3
MONSOON, DRY = [6, 7, 8, 9], [11, 12, 1, 2]


def region_cf(region: str, year: int) -> tuple[pd.DataFrame, float]:
    shp = gpd.read_file(REG / f"gadm41_Bangladesh_L1_{region}.geojson").to_crs(4326)
    geom = shp.geometry.union_all() if hasattr(shp.geometry, "union_all") else shp.unary_union
    shapes = gpd.GeoSeries([geom], index=[region], crs=4326)
    cut = atlite.Cutout(CUT / f"{region}_{year}.nc")
    mat = cut.indicatormatrix(shapes)  # area-overlap fraction per cell
    w = np.asarray(mat.sum(axis=1)).ravel()[0]
    common = dict(matrix=mat, index=shapes.index, per_unit=False, show_progress=False)
    wind = cut.wind(turbine="Enercon_E82_3000kW", add_cutout_windspeed=True, **common)
    pv = cut.pv(panel="CSi", orientation="latitude_optimal", tracking="horizontal", **common)
    # with per_unit=False and no layout, output = sum(overlap * per-unit CF); normalise
    df = pd.DataFrame({"wind": wind.values[:, 0] / w, "solar": pv.values[:, 0] / w},
                      index=pd.DatetimeIndex(wind.time.values) + TZ_OFFSET)
    area = shp.to_crs(6933).area.sum() / 1e6  # km2, equal-area CRS
    return df[df.index.year == year], area


def spells(mask: pd.Series) -> list[int]:
    runs, n = [], 0
    for v in mask.to_numpy():
        if v:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs


def metrics(h: pd.DataFrame, thr: dict) -> dict:
    d = h.resample("D").mean()
    out = {}
    for t in ("wind", "solar"):
        out[f"{t}_cf_ann"] = h[t].mean()
        out[f"{t}_cf_jjas"] = h[t][h.index.month.isin(MONSOON)].mean()
        out[f"{t}_cf_ndjf"] = h[t][h.index.month.isin(DRY)].mean()
        out[f"{t}_p10_daily"] = d[t].quantile(0.10)
        low = d[t] < thr[t]
        r = spells(low)
        out[f"{t}_drought_events"] = sum(x >= MIN_DAYS for x in r)
        out[f"{t}_drought_days"] = int(low.sum())
        out[f"{t}_longest_spell_d"] = max(r, default=0)
    out["corr_daily_wind_solar"] = d["wind"].corr(d["solar"])
    out["compound_low_days"] = int(((d["wind"] < thr["wind"]) & (d["solar"] < thr["solar"])).sum())
    out["n_hours"] = len(h)
    return out


def main() -> None:
    hourly, areas = {}, {}
    for y in YEARS:
        for r in REGIONS:
            hourly[(r, y)], areas[r] = region_cf(r, y)
            print("done", r, y, len(hourly[(r, y)]), flush=True)
    A = pd.Series(areas)
    for y in YEARS:
        hourly[("BGD", y)] = sum(hourly[(r, y)] * A[r] for r in REGIONS) / A.sum()
    rows = []
    for agg in ["BGD"] + REGIONS:
        pooled = pd.concat([hourly[(agg, y)] for y in YEARS]).resample("D").mean().dropna()
        thr = {t: DROUGHT_FRAC * pooled[t].mean() for t in ("wind", "solar")}
        for y in YEARS:
            rows.append({"aggregate": agg, "year": y, **metrics(hourly[(agg, y)], thr),
                         "thr_wind_cf": thr["wind"], "thr_solar_cf": thr["solar"]})
    m = pd.DataFrame(rows)
    # rank years nationally by distance to the shortlist mean (z-scores)
    nat = m[m["aggregate"] == "BGD"].set_index("year")
    keys = ["wind_cf_ann", "solar_cf_ann", "wind_p10_daily", "solar_p10_daily",
            "wind_longest_spell_d", "solar_longest_spell_d", "corr_daily_wind_solar"]
    z = (nat[keys] - nat[keys].mean()) / nat[keys].std(ddof=1)
    nat_dist = np.sqrt((z**2).mean(axis=1))
    m["distance_shortlist"] = m.year.map(nat_dist).where(m["aggregate"] == "BGD")
    m["rank_shortlist"] = m.year.map(nat_dist.rank().astype(int)).where(m["aggregate"] == "BGD")
    m["max_abs_z_shortlist"] = m.year.map(z.abs().max(axis=1)).where(m["aggregate"] == "BGD")
    mon = pd.read_csv(OUT / "ranking_1995_2024.csv", index_col=0)["rank"]
    m["rank_monthly_1995_2024"] = m.year.map(mon)
    m.round(4).to_csv(OUT / "hourly_metrics.csv", index=False)
    print(m[m["aggregate"] == "BGD"].round(3).to_string())
    plot(m[m["aggregate"] == "BGD"].set_index("year"))


def plot(n: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    C = {"wind": "#0072B2", "solar": "#E69F00"}  # Okabe-Ito, CVD-safe
    fig, ax = plt.subplots(1, 3, figsize=(190 / 25.4, 2.6))
    x = np.arange(len(n))
    for i, t in enumerate(("wind", "solar")):
        off = (i - 0.5) * 0.38
        ax[0].bar(x + off, n[f"{t}_cf_ann"] * 100, 0.36, color=C[t], label=t.capitalize(), hatch=None if t == "wind" else "//", edgecolor="white", lw=0)
        ax[1].bar(x + off, n[f"{t}_p10_daily"] * 100, 0.36, color=C[t], hatch=None if t == "wind" else "//", edgecolor="white", lw=0)
        ax[2].bar(x + off, n[f"{t}_longest_spell_d"], 0.36, color=C[t], hatch=None if t == "wind" else "//", edgecolor="white", lw=0)
    ax[0].bar(x, 0, color="none")
    titles = ["(a) Annual mean CF (%)", "(b) P10 daily CF (%)", f"(c) Longest spell < {int(DROUGHT_FRAC*100)} % of mean (days)"]
    for a, ttl in zip(ax, titles):
        a.set_xticks(x, n.index, rotation=45, fontsize=7)
        a.set_title(ttl, loc="left", fontsize=8)
        a.tick_params(labelsize=7)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", lw=0.4, alpha=0.4)
        lab = a.get_xticklabels()
        for l in lab:
            if l.get_text() == "2024":
                l.set_fontweight("bold")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=7, frameon=False)
    fig.text(0.5, 0.005, "Weather year (local time, UTC+6). ERA5 hourly, atlite E82 3 MW / CSi horizontal tracking; national area-weighted, no bias correction.",
             ha="center", fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(f"{FIG}.png", dpi=300)
    fig.savefig(f"{FIG}.pdf")


if __name__ == "__main__":
    main()
