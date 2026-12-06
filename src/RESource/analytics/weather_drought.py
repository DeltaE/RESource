"""Analysis helpers for area-weighted ERA5 weather-resource droughts."""

import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import Transformer
from shapely.ops import transform


def bc_cell_weights(x: np.ndarray, y: np.ndarray, boundary_path: Path) -> xr.DataArray:
    """Return BC intersection areas in square metres for a regular lon/lat grid."""
    if len(x) < 2 or len(y) < 2:
        raise ValueError("A grid with at least two coordinates per axis is required")
    dx, dy = np.diff(x), np.diff(y)
    if not np.allclose(dx, dx[0]) or not np.allclose(dy, dy[0]):
        raise ValueError("Expected a regular grid")
    boundary = gpd.read_file(boundary_path)
    if boundary.empty or boundary.crs is None:
        raise ValueError("The BC boundary must contain geometries and a CRS")
    region = boundary.to_crs("EPSG:3005").geometry.union_all()
    project = Transformer.from_crs("EPSG:4326", "EPSG:3005", always_xy=True).transform
    xx, yy = np.meshgrid(x, y)
    cells = shapely.box(
        xx.ravel() - abs(dx[0]) / 2,
        yy.ravel() - abs(dy[0]) / 2,
        xx.ravel() + abs(dx[0]) / 2,
        yy.ravel() + abs(dy[0]) / 2,
    )
    cells = np.array([transform(project, cell) for cell in cells], dtype=object)
    weights = shapely.area(shapely.intersection(cells, region)).reshape(xx.shape)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("BC does not overlap the weather grid")
    return xr.DataArray(weights, dims=("y", "x"), coords={"y": y, "x": x})


def read_hourly(
    paths: list[Path], boundary_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read province-weighted hourly fields and record input metadata.

    All positive-weight cells must be finite for a given variable and hour;
    otherwise that hourly value is missing. Overlaps use the file matching the
    UTC-8 local year, and differences between province means are recorded.
    """
    units = {
        "wnd100m": "m s**-1",
        "wnd_shear_exp": "",
        "roughness": "m",
        "influx_toa": "W m**-2",
        "influx_direct": "W m**-2",
        "influx_diffuse": "W m**-2",
        "albedo": "(0 - 1)",
        "temperature": "K",
        "soil temperature": "K",
        "dewpoint temperature": "K",
        "runoff": "m",
    }
    frames, metadata, spatial = [], [], []
    weights = None
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing annual cutout: {path}")
        with xr.open_dataset(path, chunks={}) as ds:
            missing = set(units) - set(ds.data_vars)
            if missing:
                raise ValueError(f"{path}: missing variables: {sorted(missing)}")
            for name, unit in units.items():
                if ds[name].attrs.get("units") != unit:
                    raise ValueError(
                        f"{path}: unexpected units for {name}: {ds[name].attrs.get('units')!r}"
                    )
            if weights is None:
                weights = bc_cell_weights(ds.x.values, ds.y.values, boundary_path)
            elif not np.array_equal(ds.x.values, weights.x.values) or not np.array_equal(
                ds.y.values, weights.y.values
            ):
                raise ValueError(f"{path}: weather grid differs from previous years")
            if not ds.indexes["time"].is_unique or not ds.indexes["time"].is_monotonic_increasing:
                raise ValueError(f"{path}: timestamps must be unique and ordered")
            positive = weights > 0
            means = {}
            for name in units:
                field = ds[name].where(positive)
                complete = field.notnull().where(positive, True).all(("y", "x"))
                means[name] = field.weighted(weights).mean(("y", "x")).where(complete)
            means["grid_wind"] = ds["wnd100m"].where(positive).mean("time", skipna=False)
            means["grid_solar"] = (
                (ds["influx_direct"] + ds["influx_diffuse"])
                .where(positive)
                .mean("time", skipna=False)
            )
            calculated = xr.Dataset(means).compute()
            frame = calculated[list(units)].to_dataframe()
            frame["solar_global"] = frame["influx_direct"] + frame["influx_diffuse"]
            frame["file_year"] = int(path.stem.rsplit("_", 1)[-1])
            frames.append(frame)
            grid = calculated[["grid_wind", "grid_solar"]].to_dataframe().dropna(how="all")
            grid["year"] = int(path.stem.rsplit("_", 1)[-1])
            spatial.append(grid.reset_index())
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            metadata.append(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "first_utc": str(ds.time.values[0]),
                    "last_utc": str(ds.time.values[-1]),
                    "hours": len(ds.time),
                    "module": str(ds.attrs.get("module", "unknown")),
                    "sha256": digest,
                }
            )
    hourly = pd.concat(frames).sort_index().reset_index()
    overlaps = []
    duplicate = hourly.duplicated("time", keep=False)
    for timestamp, group in hourly[duplicate].groupby("time"):
        local_year = (timestamp - pd.Timedelta(hours=8)).year
        matching = group[group["file_year"] == local_year]
        if len(matching) != 1:
            raise ValueError(f"Cannot uniquely resolve overlapping timestamp: {timestamp}")
        chosen = matching.iloc[0]
        other = group.drop(index=matching.index)
        differences = (
            other[list(units) + ["solar_global"]] - chosen[list(units) + ["solar_global"]]
        ).abs()
        overlaps.append(
            {
                "utc": str(timestamp),
                "selected_file_year": local_year,
                "other_file_years": ", ".join(map(str, other["file_year"])),
                **{f"max_difference_{name}": differences[name].max() for name in differences},
            }
        )
        hourly = hourly.drop(index=other.index)
    hourly = hourly.drop(columns="file_year").set_index("time").sort_index()
    hourly.index = pd.to_datetime(hourly.index) - pd.Timedelta(hours=8)
    hourly.index.name = "local_standard_time"
    return (
        hourly,
        pd.DataFrame(metadata),
        pd.concat(spatial, ignore_index=True),
        pd.DataFrame(overlaps),
    )


def daily_weather(hourly: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    """Aggregate complete local-standard-time days; retain missing days as NaN."""
    start = pd.Timestamp(start_year, 1, 1)
    end = pd.Timestamp(end_year + 1, 1, 1)
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    hourly = hourly.reindex(expected)
    daily = hourly.resample("D").mean().where(hourly.resample("D").count() == 24)
    daily.index.name = "date"
    return daily


def droughts(daily: pd.DataFrame, percentile: float = 0.2) -> tuple[pd.Series, pd.DataFrame]:
    """Detect consecutive days below both monthly-matched quantile thresholds."""
    if not 0 < percentile < 1:
        raise ValueError("Percentile must be between zero and one")
    names = ["wnd100m", "solar_global"]
    values = daily[names]
    thresholds = values.groupby(values.index.month).quantile(percentile)
    aligned = thresholds.reindex(values.index.month)
    aligned.index = values.index
    valid = values.notna().all(axis=1)
    flags = (values < aligned).all(axis=1).where(valid).astype("boolean")
    marked = flags.fillna(False)
    groups = marked.ne(marked.shift(fill_value=False)).cumsum()
    events = []
    for _, dates in marked[marked].groupby(groups):
        events.append({"start": dates.index[0], "end": dates.index[-1], "days": len(dates)})
    return flags, pd.DataFrame(events, columns=["start", "end", "days"])
