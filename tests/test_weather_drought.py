"""Tests for weather-resource drought detection."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from RESource.analytics import weather_drought
from RESource.analytics.weather_drought import daily_weather, droughts


def test_daily_weather_excludes_incomplete_days() -> None:
    index = pd.date_range("2020-01-01", periods=48, freq="h").delete(5)
    hourly = pd.DataFrame({"wnd100m": 1.0, "solar_global": 2.0}, index=index)
    daily = daily_weather(hourly, 2020, 2020)
    assert daily.loc["2020-01-01"].isna().all()
    assert daily.loc["2020-01-02", "wnd100m"] == 1
    assert daily.loc["2020-01-03"].isna().all()


def test_droughts_do_not_bridge_missing_days() -> None:
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    daily = pd.DataFrame(
        {
            "wnd100m": [1, 1, np.nan, 1, 1, 10, 10, 10],
            "solar_global": [1, 1, np.nan, 1, 1, 10, 10, 10],
        },
        index=dates,
    )
    flags, events = droughts(daily, 0.6)
    assert pd.isna(flags.iloc[2])
    assert events["days"].tolist() == [2, 2]


def test_drought_thresholds_are_month_specific() -> None:
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-02-01", "2020-02-02"])
    daily = pd.DataFrame({"wnd100m": [1, 3, 10, 30], "solar_global": [1, 3, 10, 30]}, index=dates)
    flags, _ = droughts(daily, 0.5)
    assert flags.tolist() == [True, False, True, False]


def test_read_hourly_checks_overlaps_and_missing_cells(tmp_path, monkeypatch) -> None:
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
    time = pd.date_range("2020-01-01 08:00", periods=2, freq="h")
    data = xr.Dataset(
        {
            name: (("time", "y", "x"), np.ones((2, 2, 2)), {"units": unit})
            for name, unit in units.items()
        },
        coords={"time": time, "x": [0.0, 1.0], "y": [0.0, 1.0]},
    )
    data["wnd100m"].values[1, 0, 0] = np.nan
    first, second = tmp_path / "BC_2020.nc", tmp_path / "BC_2021.nc"
    data.to_netcdf(first)
    data.to_netcdf(second)
    monkeypatch.setattr(
        weather_drought,
        "bc_cell_weights",
        lambda x, y, _: xr.DataArray(np.ones((2, 2)), coords={"y": y, "x": x}, dims=("y", "x")),
    )
    hourly, metadata, spatial, overlaps = weather_drought.read_hourly(
        [first, second], tmp_path / "boundary"
    )
    assert len(hourly) == 2
    assert hourly.iloc[0]["solar_global"] == 2
    assert np.isnan(hourly.iloc[1]["wnd100m"])
    assert len(metadata.iloc[0]["sha256"]) == 64
    assert set(spatial["year"]) == {2020, 2021}
    assert len(overlaps) == 2

    data["influx_direct"].values[0, 0, 0] = 100
    data.to_netcdf(second, mode="w")
    hourly, _, _, overlaps = weather_drought.read_hourly([first, second], tmp_path / "boundary")
    assert hourly.iloc[0]["solar_global"] == 2
    assert overlaps.iloc[0]["max_difference_influx_direct"] > 0
    wrong_year = tmp_path / "BC_2019.nc"
    data.to_netcdf(wrong_year)
    with pytest.raises(ValueError, match="Cannot uniquely resolve"):
        weather_drought.read_hourly([wrong_year, second], tmp_path / "boundary")
