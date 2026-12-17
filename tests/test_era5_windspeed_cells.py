"""Cells get the ERA5 mean wind speed of their own pixel, not a neighbour's."""

import numpy as np
import pandas as pd
import xarray as xr

from RESource.windspeed import assign_era5_mean_windspeed


def _wind():
    xs = np.array([-121.0, -120.75, -120.5])
    ys = np.array([55.0, 55.25])
    # Distinct constant speed per pixel: 10*iy + ix + 1
    base = (10 * np.arange(2)[:, None] + np.arange(3)[None, :] + 1).astype(float)
    data = np.broadcast_to(base, (4, 2, 3)).copy()
    data[1] *= 3  # mean over time = base * (1 + 3 + 1 + 1) / 4 = 1.5 * base
    return xr.DataArray(data, coords={"time": range(4), "y": ys, "x": xs}, dims=("time", "y", "x"))


def test_each_cell_gets_its_own_pixel_mean():
    cells = pd.DataFrame(
        {"x": [-120.75, -121.0, -120.5], "y": [55.25, 55.0, 55.25], "keep": [1, 2, 3]},
        index=["a", "b", "c"],
    )
    out = assign_era5_mean_windspeed(_wind(), cells)
    np.testing.assert_allclose(out["windspeed_ERA5"], [1.5 * 12, 1.5 * 1, 1.5 * 13])
    assert list(out.index) == ["a", "b", "c"]
    assert list(out["keep"]) == [1, 2, 3]


def test_cell_off_grid_is_nan_and_existing_column_replaced():
    cells = pd.DataFrame({"x": [-120.75, -119.0], "y": [55.0, 55.0], "windspeed_ERA5": [0.9, 0.9]})
    out = assign_era5_mean_windspeed(_wind(), cells)
    assert out["windspeed_ERA5"].iloc[0] == 1.5 * 2
    assert np.isnan(out["windspeed_ERA5"].iloc[1])
