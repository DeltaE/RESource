"""Export a RESource store's cluster availability profiles for PyPSA_BC, in UTC.

RESource stores hourly profiles on naive local standard time (the region's
``timezone_convert``, e.g. Etc/GMT+8 for BC). This script labels them with that zone,
converts them to UTC, checks the first hour against the ERA5 cutout's first timestamp,
and writes them with explicit UTC timestamps. Values are not changed or rescaled.

Usage:
    uv run python studies/2026-CAN/scripts/export_pypsa_profiles_utc.py STORE CONFIG OUTDIR [-r BC]

Writes to OUTDIR:
    <type>_cluster_profiles_utc.csv   hourly per-unit availability, one column per cluster
    <type>_clusters.csv               cluster attributes (capacity, CF, region, nearest node)
    export_manifest.json              inputs, SHA-256 of the store, checks
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import xarray as xr

from RESource.utility import load_config


def to_utc(profiles: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Label naive local-standard-time index with ``timezone`` and convert it to UTC."""
    if profiles.index.tz is not None:
        raise ValueError("profiles already carry a timezone; expected naive local time")
    out = profiles.copy()
    out.index = out.index.tz_localize(timezone).tz_convert("UTC")
    out.index.name = "snapshot_utc"
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("-r", "--region", default="BC")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tz = cfg["region_mapping"][args.region]["timezone_convert"]
    year = int(cfg["weather_year"])
    cutout = Path(cfg["weather"]["cutout"]["root"]) / cfg["country"] / f"{args.region}_{year}.nc"
    with xr.open_dataset(cutout) as ds:
        cutout_start = pd.Timestamp(ds.time.values[0]).tz_localize("UTC")
        cutout_end = pd.Timestamp(ds.time.values[-1]).tz_localize("UTC")

    args.outdir.mkdir(parents=True, exist_ok=False)
    checks = {}
    with pd.HDFStore(args.store, "r") as s:
        for rt in ("wind", "solar"):
            ts = to_utc(s[f"/timeseries/clusters/{rt}"], tz)
            clusters = s[f"/clusters/{rt}"].drop(columns="geometry", errors="ignore")
            n = len(ts)
            assert n in (8760, 8784), f"{rt}: {n} hours"
            assert ts.index.is_monotonic_increasing and not ts.index.duplicated().any()
            assert (ts.index[1:] - ts.index[:-1] == pd.Timedelta("1h")).all(), f"{rt}: gaps"
            assert ts.index[0] == cutout_start and ts.index[-1] == cutout_end, (
                f"{rt}: {ts.index[0]}..{ts.index[-1]} != cutout {cutout_start}..{cutout_end}"
            )
            assert not ts.isna().any().any() and ts.min().min() >= 0 and ts.max().max() <= 1
            assert set(ts.columns) == set(clusters.index), f"{rt}: cluster ids differ"
            ts.to_csv(args.outdir / f"{rt}_cluster_profiles_utc.csv", date_format="%Y-%m-%dT%H:%M:%SZ")
            clusters.to_csv(args.outdir / f"{rt}_clusters.csv")
            checks[rt] = {
                "clusters": len(clusters),
                "hours": n,
                "first_utc": str(ts.index[0]),
                "last_utc": str(ts.index[-1]),
                "mean_cf": round(float(ts.mean().mean()), 4),
            }
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "store": str(args.store),
        "store_sha256": sha256(args.store),
        "config": str(args.config),
        "source_timezone": tz,
        "cutout": str(cutout),
        "values": "per-unit hourly availability, copied unchanged from the store",
        "checks": checks,
    }
    (args.outdir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
