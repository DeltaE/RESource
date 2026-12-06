"""Global Wind Atlas (GWA) rescaling of ERA5 wind speeds (``RESource.windspeed``).

ERA5 cells are about 30 km across and smooth out local wind. RESource rescales each
cell's hourly series so that its *mean* equals the GWA mean speed for that cell, while
keeping the hour-to-hour shape. Toys use a 2 x 2 grid with 4 hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from RESource.windspeed import get_speed, get_XY, scale_wind


@pytest.fixture
def wnd() -> xr.DataArray:
    """Hourly 100 m wind on a 2 x 2 grid; cell (x=1, y=10) has hours [2, 4, 6, 8]."""
    data = np.zeros((4, 2, 2))
    data[:, 0, 1] = [2, 4, 6, 8]  # y=10, x=1
    data[:, 1, 0] = [5, 5, 5, 5]  # y=11, x=0
    return xr.DataArray(
        data, dims=("time", "y", "x"), coords={"time": range(4), "y": [10, 11], "x": [0, 1]}
    )


def test_rescaled_mean_equals_gwa_mean(wnd) -> None:
    """Toy: series [2, 4, 6, 8] (mean 5) with GWA mean 7.5 gives x1.5 = [3, 6, 9, 12]."""
    row = pd.Series({"x": 1, "y": 10, "windspeed_gwa": 7.5})
    out = scale_wind(row, wnd)
    np.testing.assert_allclose(out, [3, 6, 9, 12])
    assert out.mean() == pytest.approx(7.5)


def test_rescaling_keeps_hourly_shape(wnd) -> None:
    """The ratio between any two hours is unchanged (8/2 = 4 before and after)."""
    out = scale_wind(pd.Series({"x": 1, "y": 10, "windspeed_gwa": 3.0}), wnd)
    assert out[3] / out[0] == pytest.approx(4.0)


def test_method_one_reads_project_point_column(wnd) -> None:
    """Method 1 (project points) reads GWA_wind_speed instead of windspeed_gwa."""
    row = pd.Series({"x": 0, "y": 11, "GWA_wind_speed": 10.0, "windspeed_gwa": 999})
    np.testing.assert_allclose(scale_wind(row, wnd, method=1), [10, 10, 10, 10])


def test_unknown_method_is_rejected(wnd) -> None:
    with pytest.raises(ValueError, match="method"):
        scale_wind(pd.Series({"x": 1, "y": 10, "windspeed_gwa": 5}), wnd, method=3)


def test_get_xy_returns_array_indices(wnd) -> None:
    """Toy: (x=1, y=11) is column 1, row 1 of the grid."""
    assert get_XY(pd.Series({"x": 1, "y": 11}), wnd) == [1, 1]


def test_get_xy_rejects_point_off_grid(wnd) -> None:
    """Regression: used to return [0, 0] and read another cell's wind."""
    with pytest.raises(ValueError, match="not on the cutout grid"):
        get_XY(pd.Series({"x": 0.5, "y": 10}), wnd)


def test_get_speed_picks_atlas_pixel() -> None:
    """Toy 3 x 3 GWA raster, north-up. x axis [0, 1, 2], y axis [2, 1, 0].

    A turbine exactly at (x=1, y=1) reads the centre pixel (value 5).
    """
    atlas = np.arange(1, 10).reshape(3, 3)  # [[1,2,3],[4,5,6],[7,8,9]]
    xaxis = np.array([0.0, 1.0, 2.0])
    yaxis = np.array([2.0, 1.0, 0.0])
    assert get_speed(pd.Series({"x": 1.0, "y": 1.0}), xaxis, yaxis, atlas) == 5


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (0.0, 2.0, 1),  # north-west corner
        (2.0, 0.0, 9),  # south-east corner: used to raise IndexError
        (1.4, 1.6, 2),  # nearest centre is (1, 2) -> top-middle
    ],
)
def test_get_speed_nearest_pixel(x, y, expected) -> None:
    """Regression: the old lookup returned the pixel one row south."""
    atlas = np.arange(1, 10).reshape(3, 3)
    axes = (np.array([0.0, 1.0, 2.0]), np.array([2.0, 1.0, 0.0]))
    assert get_speed(pd.Series({"x": x, "y": y}), *axes, atlas) == expected


def test_get_speed_rejects_point_outside_atlas() -> None:
    atlas = np.ones((3, 3))
    axes = (np.array([0.0, 1.0, 2.0]), np.array([2.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="outside"):
        get_speed(pd.Series({"x": 5.0, "y": 1.0}), *axes, atlas)
