"""Deterministic tests for the NA-CORDEX adapter and the monthly delta method."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from RESource.climate_projection import (
    NACordexRequest,
    apply_change_factor,
    change_factor,
    monthly_climatology,
    regrid_to,
    subset_region,
)


def _daily(years, value_fn, lat=(50.0, 50.5), lon=(-120.0, -119.5)):
    time = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    data = np.empty((len(time), len(lat), len(lon)), dtype="float64")
    for i, t in enumerate(time):
        data[i] = value_fn(t)
    return xr.DataArray(
        data, coords={"time": time, "lat": list(lat), "lon": list(lon)}, dims=("time", "lat", "lon")
    )


def test_request_url_and_rcp_guard():
    url = NACordexRequest(scenario="rcp45").url
    assert url.endswith("/day/sfcWind.hist-rcp45.day.NAM-44i.raw.zarr")
    with pytest.raises(ValueError, match="RCP"):
        NACordexRequest(scenario="ssp245")


def test_monthly_climatology_and_missing_years():
    da = _daily([2000, 2001], lambda t: float(t.month))
    clim = monthly_climatology(da, 2000, 2001)
    np.testing.assert_allclose(clim.isel(lat=0, lon=0).values, np.arange(1, 13))
    with pytest.raises(ValueError, match="missing years"):
        monthly_climatology(da, 2000, 2002)


def test_change_factor_masks_calm_baseline():
    base = xr.DataArray([0.2, 4.0], dims="cell")
    fut = xr.DataArray([0.4, 5.0], dims="cell")
    cf = change_factor(base, fut, min_baseline=0.5)
    assert np.isnan(cf.values[0])
    assert cf.values[1] == pytest.approx(1.25)


def test_subset_region_rejects_unknown_member():
    da = _daily([2000], lambda t: 1.0).expand_dims(member_id=["A"])
    assert subset_region(da, (-120, 50, -119.5, 50.5), ["A"], pad=0).sizes["lat"] == 2
    with pytest.raises(KeyError):
        subset_region(da, (-120, 50, -119.5, 50.5), ["B"])


def test_regrid_then_apply_preserves_hourly_shape():
    factor = xr.DataArray(
        np.ones((12, 2, 2)) * np.arange(1, 13)[:, None, None] / 10 + 1.0,
        coords={"month": np.arange(1, 13), "lat": [50.0, 51.0], "lon": [-121.0, -120.0]},
        dims=("month", "lat", "lon"),
    )
    x = xr.DataArray([-120.75, -120.25], dims="x")
    y = xr.DataArray([50.5], dims="y")
    on_grid = regrid_to(factor, x, y)
    assert on_grid.dims == ("month", "y", "x")

    time = pd.date_range("2025-01-31 22:00", periods=4, freq="h")  # spans Jan -> Feb
    wind = xr.DataArray(
        np.full((4, 1, 2), 10.0),
        coords={"time": time, "y": [50.5], "x": [-120.75, -120.25]},
        dims=("time", "y", "x"),
    )
    scaled = apply_change_factor(wind, on_grid)
    np.testing.assert_allclose(scaled.isel(y=0, x=0).values, [11.0, 11.0, 12.0, 12.0])


def test_scale_cutout_wind_changes_only_wind(tmp_path):
    atlite = pytest.importorskip("atlite")
    from RESource.climate_projection import scale_cutout_wind

    time = pd.date_range("2025-06-01", periods=3, freq="h")
    coords = {"time": time, "y": [50.0, 50.25], "x": [-120.0, -119.75]}
    shape = (3, 2, 2)
    data = xr.Dataset(
        {
            "wnd100m": (("time", "y", "x"), np.full(shape, 8.0, dtype="float32")),
            "roughness": (("time", "y", "x"), np.full(shape, 0.1, dtype="float32")),
        },
        coords=coords,
        attrs={"module": "era5", "dx": 0.25, "dy": 0.25, "dt": "h"},
    )
    cutout = atlite.Cutout(path=tmp_path / "c.nc", data=data)
    factor = xr.DataArray(
        np.full((12, 2, 2), 0.9),
        coords={"month": np.arange(1, 13), "lat": [49.0, 51.0], "lon": [-121.0, -119.0]},
        dims=("month", "lat", "lon"),
    )
    scaled = scale_cutout_wind(cutout, factor)
    np.testing.assert_allclose(scaled.data["wnd100m"].values, 7.2, rtol=1e-6)
    np.testing.assert_allclose(scaled.data["roughness"].values, 0.1)
    np.testing.assert_allclose(cutout.data["wnd100m"].values, 8.0)  # original untouched
    assert not any(tmp_path.iterdir())  # nothing written


def test_ensemble_change_factors_drops_empty_member():
    from RESource.climate_projection import ensemble_change_factors

    good = _daily(list(range(2000, 2002)) + [2010, 2011], lambda t: 2.0 if t.year < 2005 else 3.0)
    da = xr.concat([good, good.where(False)], dim=pd.Index(["a", "b"], name="member_id"))
    cf = ensemble_change_factors(da, (2000, 2001), (2010, 2011))
    assert cf.member_id.values.tolist() == ["a"]
    np.testing.assert_allclose(cf.values, 1.5)


def test_select_corner_cases():
    from RESource.climate_projection import select_corner_cases

    t = pd.DataFrame(
        {
            "member": list("abcde"),
            "d_annual_rel_pct": [-3.0, -1.0, 0.0, 1.0, 4.0],
            "d_JJA_pp": [-1.0, -2.0, 0.0, 0.5, -0.5],
        }
    )
    assert select_corner_cases(t) == {"low": "a", "mid": "c", "high": "e", "seasonal_low": "b"}
    t.loc[1, "d_JJA_pp"] = 0.0  # seasonal minimum is now 'a', already 'low'
    assert "seasonal_low" not in select_corner_cases(t)
    with pytest.raises(ValueError, match="one row per member"):
        select_corner_cases(pd.concat([t, t]))


@pytest.mark.parametrize(
    "contiguous, n_years, suffix", [(False, 4, ".nc"), (True, 6, "_allyears.nc")]
)
def test_fetch_region_ensemble_year_selection(tmp_path, monkeypatch, contiguous, n_years, suffix):
    import RESource.climate_projection as cp

    da = _daily([2000, 2005], lambda t: 1.0).expand_dims(member_id=["A.B"]).rename("sfcWind")
    monkeypatch.setattr(cp, "open_na_cordex", lambda r: da.to_dataset())
    path = cp.fetch_region_ensemble(
        NACordexRequest(),
        (-120.0, 50.0, -119.5, 50.5),
        tmp_path,
        "T",
        baseline=(2000, 2001),
        future=(2004, 2005),
        contiguous=contiguous,
    )
    assert path.name.endswith(f"_2000-2005{suffix}")
    years = np.unique(xr.open_dataset(path).time.dt.year.values)
    assert len(years) == n_years
