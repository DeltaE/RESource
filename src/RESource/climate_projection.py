"""Climate-projection adapters and the monthly delta (change-factor) method for wind.

Scope
-----
Regional climate models give near-surface (10 m) daily wind on grids of 25-50 km.
They are too coarse and too biased to replace ERA5 hourly wind directly. This module
therefore uses the *delta method*:

1. For each climate model, compute the mean wind for each calendar month over a
   baseline window and a future window, on the model's own grid.
2. Their ratio (future / baseline) is a dimensionless monthly change factor.
3. Interpolate the factor onto an ERA5 cutout grid and multiply hourly ERA5 wind by
   the factor of each hour's month.

Hourly sequences, diurnal cycles and spatial detail stay from ERA5; only the change in
monthly mean wind comes from the climate model.

Assumptions and limitations (non-transferable; state them in any study using this)
---------------------------------------------------------------------------------
- The relative change of 10 m wind is assumed to equal the relative change at hub
  height (100 m). Changes in stability or shear are ignored.
- Changes in variability within a month (ramps, calm spells, extremes) are not
  represented. Do not use the scaled series for drought or extreme statistics.
- NA-CORDEX is driven by CMIP5 GCMs, so scenarios are RCPs (rcp45, rcp85), not SSPs.
- Grid cells with a very low baseline wind give unstable ratios and are masked.

Source
------
NA-CORDEX on AWS (anonymous): https://ncar-na-cordex.s3-us-west-2.amazonaws.com
Catalogue: ``catalogs/aws-na-cordex.csv``. Dataset DOI: 10.5065/D6SJ1JCH.
Reading the Zarr stores over HTTPS needs the optional packages ``aiohttp`` and
``requests`` (``uv run --with aiohttp ...``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

NA_CORDEX_BASE_URL = "https://ncar-na-cordex.s3-us-west-2.amazonaws.com"
NA_CORDEX_DOI = "10.5065/D6SJ1JCH"
NA_CORDEX_SCENARIOS = ("rcp45", "rcp85")

#: Baseline wind (m/s) below which a monthly ratio is masked as unstable.
DEFAULT_MIN_BASELINE_WIND = 0.5


@dataclass(frozen=True)
class NACordexRequest:
    """Identify one NA-CORDEX Zarr store.

    Attributes:
        scenario: ``"rcp45"`` or ``"rcp85"``; the store also holds the historical run.
        variable: CMIP variable name, e.g. ``"sfcWind"`` (m s-1, 10 m).
        grid: ``"NAM-44i"`` (0.5 deg) or ``"NAM-22i"`` (0.25 deg).
        bias: ``"raw"`` or ``"mbcn-gridMET"``. gridMET covers the contiguous US
            only, so use ``"raw"`` for Canada.
        frequency: Only ``"day"`` is offered for sfcWind.
    """

    scenario: str = "rcp85"
    variable: str = "sfcWind"
    grid: str = "NAM-44i"
    bias: str = "raw"
    frequency: str = "day"

    def __post_init__(self) -> None:
        if self.scenario not in NA_CORDEX_SCENARIOS:
            raise ValueError(
                f"NA-CORDEX scenario must be one of {NA_CORDEX_SCENARIOS} (CMIP5 RCPs), "
                f"got {self.scenario!r}"
            )

    @property
    def url(self) -> str:
        """HTTPS URL of the consolidated Zarr store."""
        name = f"{self.variable}.hist-{self.scenario}.{self.frequency}.{self.grid}.{self.bias}.zarr"
        return f"{NA_CORDEX_BASE_URL}/{self.frequency}/{name}"


def open_na_cordex(request: NACordexRequest) -> xr.Dataset:
    """Open an NA-CORDEX store lazily (no data is read until values are used)."""
    try:
        import aiohttp  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "Reading NA-CORDEX over HTTPS needs aiohttp; run with `uv run --with aiohttp`."
        ) from exc
    return xr.open_zarr(request.url, consolidated=True)


def subset_region(
    da: xr.DataArray,
    bounds: tuple[float, float, float, float],
    members: list[str] | None = None,
    pad: float = 1.0,
) -> xr.DataArray:
    """Cut a lat/lon box (plus ``pad`` degrees) and optionally select ensemble members.

    Args:
        da: Array with ``lat`` and ``lon`` (degrees, lon in -180..180) coordinates.
        bounds: ``(lon_min, lat_min, lon_max, lat_max)`` in degrees (EPSG:4326).
        members: ``member_id`` values to keep; ``None`` keeps all.
        pad: Margin in degrees so later interpolation has neighbours at the edges.
    """
    lon_min, lat_min, lon_max, lat_max = bounds
    out = da.sel(lat=slice(lat_min - pad, lat_max + pad), lon=slice(lon_min - pad, lon_max + pad))
    if members is not None:
        missing = sorted(set(members) - set(out.member_id.values.tolist()))
        if missing:
            raise KeyError(f"members not in store: {missing}")
        out = out.sel(member_id=members)
    return out


def monthly_climatology(da: xr.DataArray, start_year: int, end_year: int) -> xr.DataArray:
    """Mean for each calendar month over the inclusive years ``start_year..end_year``.

    Raises:
        ValueError: if any year of the window is missing from ``da``.
    """
    window = da.sel(time=slice(f"{start_year}-01-01", f"{end_year}-12-31"))
    years = set(np.unique(window.time.dt.year.values).tolist())
    expected = set(range(start_year, end_year + 1))
    if years != expected:
        raise ValueError(f"window {start_year}-{end_year} missing years {sorted(expected - years)}")
    return window.groupby("time.month").mean("time")


def change_factor(
    baseline: xr.DataArray,
    future: xr.DataArray,
    min_baseline: float = DEFAULT_MIN_BASELINE_WIND,
) -> xr.DataArray:
    """Monthly ratio future / baseline; NaN where baseline wind < ``min_baseline`` m/s."""
    ratio = future / baseline
    ratio = ratio.where(baseline >= min_baseline)
    ratio.name = "wind_change_factor"
    ratio.attrs = {"units": "1", "long_name": "future / baseline monthly mean wind speed"}
    return ratio


def regrid_to(
    factor: xr.DataArray, x: xr.DataArray, y: xr.DataArray, x_name: str = "x", y_name: str = "y"
) -> xr.DataArray:
    """Interpolate a lat/lon factor bilinearly onto target lon (``x``) / lat (``y``).

    Cells where bilinear interpolation meets a masked neighbour fall back to nearest.
    """
    target = {
        "lon": xr.DataArray(np.asarray(x), dims=x_name),
        "lat": xr.DataArray(np.asarray(y), dims=y_name),
    }
    out = factor.interp(target, method="linear").fillna(factor.interp(target, method="nearest"))
    out = out.drop_vars(["lon", "lat"], errors="ignore")
    return out.assign_coords({x_name: np.asarray(x), y_name: np.asarray(y)})


def apply_change_factor(wind: xr.DataArray, factor: xr.DataArray) -> xr.DataArray:
    """Scale hourly wind by the monthly factor of each time step's calendar month.

    Args:
        wind: Wind speed with a ``time`` dimension and the same spatial grid as ``factor``.
        factor: Change factor with a ``month`` (1..12) dimension, already on ``wind``'s grid.
    """
    if set(factor.month.values.tolist()) != set(range(1, 13)):
        raise ValueError("factor must contain all 12 months")
    per_step = factor.sel(month=wind.time.dt.month).drop_vars("month")
    scaled = wind * per_step
    scaled.attrs = {**wind.attrs, "climate_change_factor": "monthly delta method"}
    return scaled


def scale_cutout_wind(cutout, factor: xr.DataArray, wind_var: str = "wnd100m"):
    """Return an in-memory atlite cutout whose ``wind_var`` is scaled by a monthly factor.

    Nothing is written to disk. Every other variable (roughness, shear, ...) is kept, so
    atlite's hub-height extrapolation and power curve run exactly as for the original
    cutout; only the wind speed carries the climate signal.

    Args:
        cutout: An ``atlite.Cutout`` with ``x``/``y`` lon/lat coordinates.
        factor: Monthly change factor (``month`` x lat x lon), any grid; it is
            interpolated onto the cutout grid with :func:`regrid_to`.
        wind_var: Cutout variable to scale.
    """
    import atlite

    on_grid = regrid_to(factor, cutout.data.x, cutout.data.y)
    data = cutout.data.copy()
    wind = data[wind_var]
    data[wind_var] = apply_change_factor(wind, on_grid).astype(wind.dtype).transpose(*wind.dims)
    path = Path(cutout.path)
    virtual = path.with_name(f"{path.stem}__delta_in_memory.nc")
    if virtual.exists():  # atlite would load that file instead of `data`
        raise FileExistsError(virtual)
    return atlite.Cutout(path=virtual, data=data)
