import inspect

import atlite
import geopandas as gpd
import numpy as np
import pandas as pd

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

    # Calculate yearly mean windspeed
    wnd_ymean_df = (
        cutout.data.wnd100m.groupby("time.year")
        .mean("time")
        .to_dataframe(name="windspeed_ERA5")
        .reset_index()
    )

    # Create a GeoDataFrame for spatial join
    wnd_ymean_gdf = gpd.GeoDataFrame(
        wnd_ymean_df, geometry=gpd.points_from_xy(wnd_ymean_df["x"], wnd_ymean_df["y"])
    )
    wnd_ymean_gdf.crs = region_grid_cells.crs

    # Perform spatial join and drop unnecessary columns
    region_grid_cells = gpd.sjoin(
        region_grid_cells.rename(columns={"x": "x_dup", "y": "y_dup"}),
        wnd_ymean_gdf,
        predicate="intersects",
    ).drop(columns=["x_dup", "y_dup", "lon", "lat", "index_right", "year"])

    # Handle potential duplicate indices
    # Resetting index to ensure unique index after join
    # region_grid_cells = region_grid_cells.reset_index(drop=True)
    region_grid_cells = region_grid_cells.drop_duplicates(subset=["geometry"])

    return region_grid_cells


def scale_wind(row: pd.Series, wnd, method=2):
    """Scale ERA5 wind speeds using site-specific correction factors.

    Applies wind speed scaling corrections to account for local topography,
    surface roughness, and other site-specific factors not captured in
    coarse-resolution ERA5 data.

    Args:
        row: Row containing wind asset data with scaling parameters
        wnd: Wind speed data array from ERA5
        method: Scaling method identifier (default: 2)

    Returns:
        Scaled wind speed data adjusted for local conditions

    Args:
        row (pd.Series): A row from the `wind_assets.csv` DataFrame containing wind asset
            information, including coordinates (`x`, `y`) and scaling factors
            (`GWA_wind_speed` or `windspeed_gwa`).
        wnd (xarray.DataArray): The ERA5 wind speed data array (e.g., `cutout.data.wnd100m`).
        method (int, optional): The scaling method to use. Defaults to 2.
            - Method 1: Scales using `row['GWA_wind_speed']` (preferred for specific project points).
            - Method 2: Scales using `row['windspeed_gwa']` (preferred for ERA5 grid cells, default).
    Returns:
        np.ndarray: The scaled wind speed values at the specified location.
    Notes:
        - The function selects wind speed data at the location specified by `row['x']`
          and `row['y']` using the `wnd.sel()` method.
        - The scaling factor is applied by dividing the wind speed at the location by
          its mean and multiplying by the corresponding scaling factor from the row.

    """
    wind_at_location = wnd.sel(x=row["x"], y=row["y"]).values

    if method not in (1, 2):
        raise ValueError(f"Unknown wind scaling method {method!r}; use 1 or 2.")
    if method == 1:
        scaled = (
            wind_at_location * row["GWA_wind_speed"] / np.mean(wind_at_location)
        )  # method1 , preferably for specific project points
    if method == 2:
        scaled = (
            wind_at_location * row["windspeed_gwa"] / np.mean(wind_at_location)
        )  # method2, preferably for ERA5 grid cells

    return scaled


def rescale_cutout_windspeed(cutout: atlite.Cutout, wind_assets: pd.DataFrame):

    # The wind data is the main target here
    wnd = cutout.data.wnd100m

    # Select the nearest squares on the ERA5 grid for each wind turbine farm
    nearest = cutout.data.sel(
        {"x": wind_assets.x.values, "y": wind_assets.y.values}, "nearest"
    ).coords
    x_near = nearest.get("x").values
    y_near = nearest.get("y").values

    # Put these matched squares into the dataframe to line them up nice
    wind_assets["x"] = x_near
    wind_assets["y"] = y_near

    # Get scaled wind values and x-y coords
    utils.print_info(
        f"{__name__}| @Line {inspect.currentframe().f_lineno + 1} | ⚠️ Initiating Memory intensive process and may take a while to process..."
    )
    # `wnd` is dask-backed (cutout data is lazy by design). scale_wind() and
    # get_XY() below call .sel(...).values once per grid cell, which — left
    # lazy — re-triggers a fresh disk read of the underlying netCDF chunks
    # on every single call, even for cells that share the same ERA5 pixel.
    # Loading once here turns those into in-memory NumPy lookups.
    wnd = wnd.load()
    scaled_wind = wind_assets.apply(lambda x: scale_wind(x, wnd), axis=1)
    xy = wind_assets.apply(lambda x: get_XY(x, wnd), axis=1)

    # Combine scaled_wind and xy an reformat a bit
    scaled_wind_xy = (
        pd.DataFrame(data={"Wind": scaled_wind, "XY": xy}).dropna().reset_index()
    )  # .drop(columns='index')

    # This will be used to hold the data array values to be assigned back to the cutout's dataset
    to_data_array = wnd

    # Writing the data in scaledWindXY into toDataArray
    for i in range(scaled_wind_xy.index.size):
        # to_data_array[time, y, x], scaledWind.Wind contains the scaled hourly wind at location y, x
        to_data_array[:, scaled_wind_xy.loc[i].XY[1], scaled_wind_xy.loc[i].XY[0]] = (
            scaled_wind_xy.loc[i].Wind
        )

    # Overwriting the wind data in the cutout with the scaled data
    wnd.data = to_data_array

    return cutout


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
