"""ERA5 monthly-means weather-year screen for Bangladesh (step 1 of weather-year-selection).

Usage:
    uv run python studies/2026-BGD/scripts/era5_monthly_screen.py [--fetch] \
        [--start 1991] [--end 2024] [--study-year 2024]

Data: ERA5 monthly averaged data on single levels from 1940 to present,
DOI 10.24381/cds.f17050d7, product monthly_averaged_reanalysis, 0.25 deg.
Credentials: ~/.cdsapirc (read by cdsapi; never printed here).
Raw file: data/downloaded_data/era5_monthly/Bangladesh/ (git-ignored).
Outputs: studies/2026-BGD/weather_year/.

Limitations: wind speed is |mean(u), mean(v)| of monthly-mean components, which
underestimates mean speed (vector averaging cancels direction changes); used only
for ranking anomalies. Box average includes sea and Indian land cells (no land mask).
Monthly means cannot resolve hourly/daily droughts or wind-solar correlation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/downloaded_data/era5_monthly/Bangladesh"
OUT_DIR = ROOT / "studies/2026-BGD/weather_year"
# Union of BD-01..BD-08 cutout extents (config/BGD/base.yaml regions), deg E/N.
AREA = [26.75, 88.0, 20.5, 92.75]  # N, W, S, E (CDS order)
VARS = [
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "surface_solar_radiation_downwards",
    "2m_temperature",
]
MONSOON = [6, 7, 8, 9]  # JJAS
DRY = [11, 12, 1, 2]  # NDJF within the same calendar year


def fetch(start: int, end: int, target: Path) -> None:
    import cdsapi  # credentials from ~/.cdsapirc

    target.parent.mkdir(parents=True, exist_ok=True)
    req = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": VARS,
        "year": [str(y) for y in range(start, end + 1)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": ["00:00"],
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    cdsapi.Client(quiet=True).retrieve(
        "reanalysis-era5-single-levels-monthly-means", req, str(target)
    )


def box_mean(ds: xr.Dataset) -> pd.DataFrame:
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    w = np.cos(np.deg2rad(ds.latitude))
    m = ds.weighted(w).mean(["latitude", "longitude"])
    df = pd.DataFrame(
        {
            "ws100": np.hypot(m["u100"], m["v100"]).values,  # m/s (approximation)
            "ssrd": (m["ssrd"] / 3.6e6).values,  # J/m2/day -> kWh/m2/day
            "t2m": (m["t2m"] - 273.15).values,  # degC
        },
        index=pd.DatetimeIndex(ds[tname].values),
    )
    df["year"], df["month"] = df.index.year, df.index.month
    return df


def per_year(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("year")
    out = pd.DataFrame({f"{v}_ann": g[v].mean() for v in ("ws100", "ssrd", "t2m")})
    for v in ("ws100", "ssrd"):
        out[f"{v}_jjas"] = df[df.month.isin(MONSOON)].groupby("year")[v].mean()
        out[f"{v}_ndjf"] = df[df.month.isin(DRY)].groupby("year")[v].mean()
    return out


def score(df: pd.DataFrame, years: range, detrend_ssrd: bool = False) -> pd.DataFrame:
    d = df[df.year.isin(years)].copy()
    if detrend_ssrd:
        for m in range(1, 13):
            s = d.month == m
            yrs = d.loc[s, "year"].to_numpy(float)
            x = d.loc[s, "ssrd"].to_numpy(float)
            c = np.polyfit(yrs, x, 1)
            d.loc[s, "ssrd"] = x - np.polyval(c, yrs) + x.mean()
    py = per_year(d)
    z = (py - py.mean()) / py.std(ddof=1)
    res = z.add_prefix("z_")
    for v in ("ws100", "ssrd"):
        clim = d.groupby("month")[v].agg(["mean", "std"])
        zm = (d[v].values - clim.loc[d.month, "mean"].values) / clim.loc[d.month, "std"].values
        res[f"rmse_monthly_{v}"] = pd.Series(zm, index=d.year.values).pow(2).groupby(level=0).mean() ** 0.5
    comps = ["z_ws100_ann", "z_ssrd_ann", "rmse_monthly_ws100", "rmse_monthly_ssrd"]
    res["distance"] = np.sqrt((res[comps] ** 2).mean(axis=1))
    res["rank"] = res["distance"].rank().astype(int)
    zcols = [c for c in res if c.startswith("z_")]
    res["max_abs_z"] = res[zcols].abs().max(axis=1)
    res["flag_gt1sd"] = res[zcols].abs().gt(1).apply(lambda r: ";".join(c[2:] for c in zcols if r[c]), axis=1)
    return pd.concat([py, res], axis=1).sort_values("rank")


def plot(base: pd.DataFrame, study_year: int, path: Path) -> None:
    import matplotlib.pyplot as plt

    b = base.sort_index()
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    for ax, col, lab in zip(axes, ["z_ws100_ann", "z_ssrd_ann"],
                            ["100 m wind speed (approx.)", "Surface solar radiation (SSRD)"]):
        colors = ["#c2410c" if y == study_year else "#94a3b8" for y in b.index]
        ax.bar(b.index, b[col], color=colors, width=0.8)
        for s in (-1, 1):
            ax.axhline(s, color="#64748b", lw=0.8, ls="--")
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_ylabel("Annual anomaly (SD)")
        ax.set_title(lab, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel(f"Year (highlighted: {study_year}; dashed: +/-1 SD; climatology {b.index.min()}-{b.index.max()})")
    fig.suptitle("ERA5 monthly means, box 88.0-92.75E 20.5-26.75N", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--start", type=int, default=1991)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--study-year", type=int, default=2024)
    a = ap.parse_args()
    raw = RAW_DIR / f"era5_monthly_BGD_{a.start}_{a.end}.nc"
    if a.fetch or not raw.exists():
        fetch(a.start, a.end, raw)
    import zipfile

    if zipfile.is_zipfile(raw):  # CDS returns a zip of per-stepType netCDFs
        xdir = raw.parent / "extracted"
        zipfile.ZipFile(raw).extractall(xdir)
        parts = []
        for p in sorted(xdir.glob("*.nc")):
            part = xr.open_dataset(p).drop_vars(["number", "expver"], errors="ignore")
            # streams carry different valid_time hours (00 vs 06 UTC); align to month start
            part["valid_time"] = part["valid_time"].dt.floor("D")
            parts.append(part)
        ds = xr.merge(parts, compat="override")
    else:
        ds = xr.open_dataset(raw)
    df = box_mean(ds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = {
        "1995_2024": score(df, range(1995, 2025)),
        "1991_2020": score(df, range(1991, 2021)),
        "1995_2024_ssrd_detrended": score(df, range(1995, 2025), detrend_ssrd=True),
    }
    for k, r in runs.items():
        r.round(4).to_csv(OUT_DIR / f"ranking_{k}.csv", index_label="year")
    df.round(4).to_csv(OUT_DIR / "monthly_box_means.csv")
    plot(runs["1995_2024"], a.study_year, OUT_DIR / "annual_anomalies_1995_2024.png")
    for k, r in runs.items():
        y = a.study_year
        line = f"{k}: {y} rank " + (f"{r.loc[y, 'rank']}/{len(r)} dist {r.loc[y, 'distance']:.2f} flags [{r.loc[y, 'flag_gt1sd']}]" if y in r.index else "n/a")
        print(line)
        print("  top5:", list(r.index[:5]), "| lowest wind:", r["ws100_ann"].idxmin(), "| lowest ssrd:", r["ssrd_ann"].idxmin())


if __name__ == "__main__":
    main()
