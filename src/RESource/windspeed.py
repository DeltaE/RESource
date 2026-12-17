import copy
from pathlib import Path

import atlite
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

import RESource.utility as utils

PRINT_LEVEL_BASE = 3


def impute_ERA5_windspeed_to_Cells(
    cutout: atlite.Cutout, region_grid_cells: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Extract yearly mean wind speeds from ERA5 cutout and assign to grid cells.

    Calculates annual average wind speeds from hourly ERA5 data and spatially
    joins the results to the grid cell geometries for renewable energy assessment.

    Args:
        cutout: Atlite cutout object containing ERA5 wind speed data
        region_grid_cells: Grid cells covering the analysis region

    Returns:
        gpd.GeoDataFrame: Grid cells with added 'windspeed_ERA5' column containing
                         annual mean wind speeds at 100m height
    """
    utils.print_update(
        level=PRINT_LEVEL_BASE + 1,
        message=f"{__name__}| Calculating yearly mean windspeed and imputing to provincial Grid Cells named as 'windspeed_ERA5'",
    )

    return assign_era5_mean_windspeed(cutout.data["wnd100m"], region_grid_cells)


def assign_era5_mean_windspeed(
    wnd100m: xr.DataArray, cells: pd.DataFrame, tolerance: float = 1e-6
) -> pd.DataFrame:
    """Return ``cells`` with ``windspeed_ERA5``: the time-mean of ``wnd100m`` at each cell's pixel.

    Cells are matched to ERA5 pixels by their ``x``/``y`` centre coordinates, which are the
    cutout grid coordinates. An earlier version used a spatial join of pixel centres with
    cell polygons; centres on shared polygon edges matched several cells and
    ``drop_duplicates`` kept an arbitrary pixel, so about a third of BC cells got a
    neighbour's (or a wrong) value and others were dropped. Cells whose centre is not a
    cutout pixel get NaN. All input rows and columns are kept.

    Args:
        wnd100m: Hourly 100 m wind speed (m/s) with ``time``, ``y`` and ``x`` dimensions.
        cells: Grid cells with ``x`` (longitude) and ``y`` (latitude) columns.
        tolerance: Largest coordinate difference (degrees) accepted as the same pixel.

    Returns:
        A copy of ``cells`` with ``windspeed_ERA5`` (m/s) replaced or added.
    """
    mean = wnd100m.mean("time")
    xs = mean["x"].to_numpy()
    ys = mean["y"].to_numpy()
    cx = cells["x"].to_numpy(dtype=float)
    cy = cells["y"].to_numpy(dtype=float)
    ix = np.abs(cx[:, None] - xs[None, :]).argmin(axis=1)
    iy = np.abs(cy[:, None] - ys[None, :]).argmin(axis=1)
    on_grid = (np.abs(xs[ix] - cx) <= tolerance) & (np.abs(ys[iy] - cy) <= tolerance)
    values = mean.transpose("y", "x").to_numpy()[iy, ix].astype(float)
    out = cells.copy()
    out["windspeed_ERA5"] = np.where(on_grid, values, np.nan)
    return out


def scale_wind(row: pd.Series, wnd, method=2, reference_mean: float | None = None):
    """Scale ERA5 wind speeds at one grid cell to the Global Wind Atlas (GWA) mean.

    Args:
        row (pd.Series): Asset or cell with grid coordinates (``x``, ``y``) and a GWA mean
            wind speed (``GWA_wind_speed`` for method 1, ``windspeed_gwa`` for method 2).
        wnd (xarray.DataArray): ERA5 hourly wind speed (e.g. ``cutout.data.wnd100m``).
        method (int, optional): 1 = project points (``GWA_wind_speed``), 2 = ERA5 grid
            cells (``windspeed_gwa``, default).
        reference_mean (float, optional): ERA5 mean wind speed at this cell over a
            multi-year reference period. If given, the factor is
            ``GWA / reference_mean`` and is the same for every weather year, so a windy
            year stays windy. If omitted, the factor is ``GWA / mean of this series``:
            every year then has exactly the GWA mean and year-to-year variability is lost.

    Returns:
        np.ndarray: The scaled hourly wind speed at the cell.
    """
    wind_at_location = wnd.sel(x=row["x"], y=row["y"]).values

    if method not in (1, 2):
        raise ValueError(f"Unknown wind scaling method {method!r}; use 1 or 2.")
    gwa = row["GWA_wind_speed"] if method == 1 else row["windspeed_gwa"]
    denominator = np.mean(wind_at_location) if reference_mean is None else reference_mean
    return wind_at_location * gwa / denominator


def era5_reference_mean(cutout_paths: list[Path]) -> xr.DataArray:
    """Mean ERA5 100 m wind speed per grid cell over several annual cutouts.

    Each year gets equal weight. All cutouts must share one grid.

    Args:
        cutout_paths: Annual cutout files (netCDF) of the reference period.

    Returns:
        xr.DataArray: Mean wind speed (m/s) with dimensions ``(y, x)``.
    """
    if not cutout_paths:
        raise ValueError("era5_reference_mean needs at least one cutout")
    means = []
    for path in cutout_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"reference cutout missing: {path}")
        with xr.open_dataset(path) as ds:
            means.append(ds["wnd100m"].mean("time").load())
    grid = means[0]
    for path, m in zip(cutout_paths[1:], means[1:], strict=True):
        if not (np.array_equal(m.x, grid.x) and np.array_equal(m.y, grid.y)):
            raise ValueError(f"cutout grid differs from {cutout_paths[0]}: {path}")
    return xr.concat(means, dim="year").mean("year")


def cell_passes(cells: pd.DataFrame) -> pd.Series:
    """Pass number per cell so that no pass holds two cells on the same ERA5 pixel.

    Cells of different regions can share one ERA5 pixel. A cutout pixel holds a single
    wind series, so such cells must be rescaled and converted in separate passes to keep
    their own GWA factor. Pass 0 holds the first cell of every pixel, pass 1 the second,
    and so on, in the order of ``cells``.
    """
    return cells.groupby([cells["x"], cells["y"]], sort=False).cumcount().rename("pass")


def rescale_cutout_windspeed(
    cutout: atlite.Cutout,
    wind_assets: pd.DataFrame,
    reference_mean: xr.DataArray | None = None,
) -> atlite.Cutout:
    """Return a copy of ``cutout`` whose 100 m wind speed is scaled to GWA at the given cells.

    Each pixel holding a cell is multiplied by one factor, ``windspeed_gwa / ERA5 mean``.
    The ERA5 mean is ``reference_mean`` at that pixel when given (fixed across years),
    else the pixel's mean in this cutout (every year forced to the GWA mean). Pixels
    without a cell keep ERA5. A cell without a GWA value (NaN) keeps ERA5 at its pixel
    (factor 1) and is reported, so the NaN cannot reach neighbouring cells through
    atlite's area aggregation. The input cutout and ``wind_assets`` are not changed.

    Args:
        cutout: Annual ERA5 cutout.
        wind_assets: Cells with ``x``, ``y`` and ``windspeed_gwa``; at most one per pixel
            (split with :func:`cell_passes` first).
        reference_mean: Optional multi-year ERA5 mean from :func:`era5_reference_mean`.

    Raises:
        ValueError: If two cells fall on the same pixel, or ``reference_mean`` is not on
            the cutout grid.
    """
    wnd = cutout.data["wnd100m"]
    nearest = cutout.data.sel(
        {"x": wind_assets["x"].values, "y": wind_assets["y"].values}, "nearest"
    )
    xs = pd.Index(wnd.x.values).get_indexer(nearest.x.values)
    ys = pd.Index(wnd.y.values).get_indexer(nearest.y.values)
    pixels = pd.Series(list(zip(ys, xs, strict=True)), index=wind_assets.index)
    if pixels.duplicated().any():
        dup = list(wind_assets.index[pixels.duplicated(keep=False)])[:6]
        raise ValueError(f"cells share an ERA5 pixel; split them with cell_passes(): {dup}")

    if reference_mean is not None:
        if not (
            np.array_equal(reference_mean.x, wnd.x) and np.array_equal(reference_mean.y, wnd.y)
        ):
            raise ValueError("reference_mean is not on the cutout grid")
        denom = reference_mean.values[ys, xs]
    else:
        denom = wnd.mean("time").values[ys, xs]

    gwa = wind_assets["windspeed_gwa"].to_numpy(dtype=float)
    factor = gwa / denom
    missing = ~np.isfinite(factor)
    if missing.any():
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| {int(missing.sum())} cell(s) without a usable GWA factor keep ERA5 "
            f"wind (factor 1): {list(wind_assets.index[missing])}",
        )
        factor = np.where(missing, 1.0, factor)

    grid = np.ones((wnd.sizes["y"], wnd.sizes["x"]))
    grid[ys, xs] = factor
    factor_da = xr.DataArray(grid, dims=("y", "x"), coords={"y": wnd.y, "x": wnd.x})

    scaled = copy.copy(cutout)
    scaled.data = cutout.data.assign(wnd100m=(wnd * factor_da).astype(wnd.dtype))
    return scaled


def get_speed(row, xaxis, yaxis, data):
    """
    Function to return wind speed of closest pixel for a turbine
    Used in get_wind_coords()

    Args:
        row = Some row in the wind_assets.csv data frame
        xaxis = Linear space ranging from westmost point on wind_atlas to eastmost point on wind_atlas
        yaxis = Linear space ranging from northmost point on wind_atlas to southmost point on wind_atlas
        data = The wind_atlas .tif data
    """
    # Nearest pixel centre on each axis. The previous searchsorted-based lookup
    # returned the pixel one row south of the point (and indexed past the last row
    # for points on the southern edge).
    xaxis = np.asarray(xaxis, dtype=float)
    yaxis = np.asarray(yaxis, dtype=float)
    xIdx = int(np.abs(xaxis - row["x"]).argmin())
    yIdx = int(np.abs(yaxis - row["y"]).argmin())
    dx = abs(xaxis[1] - xaxis[0]) if xaxis.size > 1 else 0.0
    dy = abs(yaxis[1] - yaxis[0]) if yaxis.size > 1 else 0.0
    if abs(xaxis[xIdx] - row["x"]) > dx / 2 + 1e-9 or abs(yaxis[yIdx] - row["y"]) > dy / 2 + 1e-9:
        raise ValueError(f"Point (x={row['x']}, y={row['y']}) lies outside the wind atlas.")

    return data[yIdx][xIdx]  # Return the wind speed at the indices


# Generate a data frame that matches wind speeds from Global Wind Atlas to latitude/longitude values for scaling the cutout speeds


def get_wind_coords(assets, wind_atlas, wind_geojson):
    """
    assets = The data frame for wind_assets.csv
    wind_atlas = The Global Wind Atlas wind speed data from the .tif file
    wind_geojson = The Global Wind Atlas geojson data which creates the shape for BC

    Returns:
        _type_: _description_

    """
    # Store longitude and latitude values in a list for processing.
    longitudes = [
        wind_geojson[i][0][j][0]
        for i in range(len(wind_geojson))
        for j in range(len(wind_geojson[i][0]))
    ]  # [lon, lat], choose index 0
    latitudes = [
        wind_geojson[i][0][j][1]
        for i in range(len(wind_geojson))
        for j in range(len(wind_geojson[i][0]))
    ]  # [lon, lat], choose index 1

    # Get latitude and longitude values to construct a bounding box for the wind speed data in latitude longitude format
    west = min(longitudes)
    north = max(latitudes)  # Upper left corner
    east = max(longitudes)
    south = min(latitudes)  # Lower right corner

    # Get x and y axis as linearly spaced longitudes and latitudes from the values calculated above
    xaxis = np.linspace(west, east, wind_atlas.shape[1])
    yaxis = np.linspace(north, south, wind_atlas.shape[0])

    # Match speeds of turbines to Global Wind Atlas
    wind_coords = assets.apply(lambda x: get_speed(x, xaxis, yaxis, wind_atlas), axis=1)

    return wind_coords


def get_XY(row, wnd):
    """
    Function to get INDEX values of the square in the ERA5 data array is
    Used in generate_wind_ts()
    row = Some row in the wind_assets.csv data frame
    wnd = cutout.wnd100m.data
    """
    xs = np.flatnonzero(wnd.x.values == row["x"])
    ys = np.flatnonzero(wnd.y.values == row["y"])
    if xs.size == 0 or ys.size == 0:
        # Previously fell back to index 0, silently reading another cell's wind.
        raise ValueError(f"Cell (x={row['x']}, y={row['y']}) is not on the cutout grid.")
    return [int(xs[0]), int(ys[0])]
