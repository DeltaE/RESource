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

from RESource.windspeed import (
    cell_passes,
    era5_reference_mean,
    get_speed,
    get_XY,
    rescale_cutout_windspeed,
    scale_wind,
)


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


# --- Fixed reference factor, shared pixels and missing GWA values -------------------------


class _ToyCutout:
    """Stand-in for atlite.Cutout: only ``.data`` is used by rescale_cutout_windspeed."""

    def __init__(self, data: xr.Dataset) -> None:
        self.data = data


@pytest.fixture
def cutout(wnd) -> _ToyCutout:
    return _ToyCutout(xr.Dataset({"wnd100m": wnd}))


def test_reference_mean_keeps_year_to_year_difference(wnd) -> None:
    """Toy: series mean 5, reference (long-term) mean 4, GWA 8 -> factor 2, mean 10, not 8."""
    out = scale_wind(pd.Series({"x": 1, "y": 10, "windspeed_gwa": 8.0}), wnd, reference_mean=4.0)
    np.testing.assert_allclose(out, [4, 8, 12, 16])


def test_cell_passes_separate_cells_on_one_pixel() -> None:
    """Two regions' cells on pixel (1, 10) go to passes 0 and 1; the lone cell to pass 0."""
    cells = pd.DataFrame({"x": [1, 1, 0], "y": [10, 10, 11]}, index=["A_1_10", "B_1_10", "A_0_11"])
    assert cell_passes(cells).tolist() == [0, 1, 0]


def test_rescale_uses_fixed_reference_factor(cutout) -> None:
    """Toy: GWA 6 / reference mean 3 = factor 2 at pixel (1, 10); other pixels unchanged."""
    cells = pd.DataFrame({"x": [1], "y": [10], "windspeed_gwa": [6.0]}, index=["c"])
    ref = xr.full_like(cutout.data["wnd100m"].isel(time=0, drop=True), 3.0)
    out = rescale_cutout_windspeed(cutout, cells, reference_mean=ref)
    np.testing.assert_allclose(out.data["wnd100m"].sel(x=1, y=10), [4, 8, 12, 16])
    np.testing.assert_allclose(out.data["wnd100m"].sel(x=0, y=11), [5, 5, 5, 5])


def test_rescale_without_reference_matches_gwa_mean(cutout) -> None:
    """Default keeps the old behaviour: the pixel's mean becomes the GWA mean (7.5)."""
    cells = pd.DataFrame({"x": [1], "y": [10], "windspeed_gwa": [7.5]}, index=["c"])
    out = rescale_cutout_windspeed(cutout, cells)
    assert float(out.data["wnd100m"].sel(x=1, y=10).mean()) == pytest.approx(7.5)


def test_rescale_leaves_inputs_unchanged(cutout) -> None:
    """Regression: the cutout's wind and the cells' x/y used to be overwritten in place."""
    cells = pd.DataFrame({"x": [1.1], "y": [10.1], "windspeed_gwa": [7.5]}, index=["c"])
    before = cutout.data["wnd100m"].copy()
    rescale_cutout_windspeed(cutout, cells)
    xr.testing.assert_equal(cutout.data["wnd100m"], before)
    assert cells.loc["c", "x"] == 1.1


def test_rescale_missing_gwa_keeps_era5_not_nan(cutout) -> None:
    """Regression: a NaN GWA value made the pixel NaN, and atlite returned 0 for neighbours."""
    cells = pd.DataFrame({"x": [1], "y": [10], "windspeed_gwa": [np.nan]}, index=["c"])
    out = rescale_cutout_windspeed(cutout, cells)
    np.testing.assert_allclose(out.data["wnd100m"].sel(x=1, y=10), [2, 4, 6, 8])
    assert not np.isnan(out.data["wnd100m"].values).any()


def test_rescale_rejects_cells_sharing_a_pixel(cutout) -> None:
    """Regression: the last cell on a shared pixel silently overwrote the others' factor."""
    cells = pd.DataFrame(
        {"x": [1, 1], "y": [10, 10], "windspeed_gwa": [5.0, 9.0]}, index=["a", "b"]
    )
    with pytest.raises(ValueError, match="share an ERA5 pixel"):
        rescale_cutout_windspeed(cutout, cells)


def test_era5_reference_mean_averages_years(tmp_path, wnd) -> None:
    """Toy: two years with pixel means 5 and 7 give a reference mean of 6."""
    paths = []
    for i, shift in enumerate([0.0, 2.0]):
        path = tmp_path / f"toy_{i}.nc"
        xr.Dataset({"wnd100m": wnd + shift}).to_netcdf(path)
        paths.append(path)
    ref = era5_reference_mean(paths)
    assert float(ref.sel(x=1, y=10)) == pytest.approx(6.0)


def test_era5_reference_mean_requires_files(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        era5_reference_mean([tmp_path / "missing.nc"])
