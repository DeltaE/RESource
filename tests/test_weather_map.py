"""Tests for annual cutout map aggregation and fixed scales."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from RESource.analytics import weather_map
from RESource.analytics.weather_map import EXPECTED_UNITS, FIELDS, annual_fields, render_html


def test_annual_fields_circular_and_missing_values() -> None:
    coords = {"time": pd.date_range("2020-01-01", periods=2, freq="h"), "y": [50], "x": [-120]}
    ds = xr.Dataset(
        {name: (("time", "y", "x"), np.ones((2, 1, 1))) for name in FIELDS if name != "height"},
        coords=coords,
    )
    ds["height"] = xr.DataArray([[100.0]], dims=("y", "x"))
    for angle in ("wnd_azimuth", "solar_azimuth"):
        ds[angle].values[:, 0, 0] = np.deg2rad([359, 1])
    ds["temperature"].values[:, 0, 0] = [273.15, 275.15]
    ds["roughness"].values[0, 0, 0] = np.nan
    result = annual_fields(ds)
    assert min(result.wnd_azimuth.item(), 360 - result.wnd_azimuth.item()) < 1e-5
    assert result.temperature.item() == pytest.approx(1.0)
    assert np.isnan(result.roughness.item())
    assert result.solar_global.item() == 2
    assert result.height.item() == 100


def test_html_fixed_ranges_and_baseline() -> None:
    values = {name: np.array([[[1.0]], [[3.0]]]) for name in (*FIELDS, "solar_global")}
    document = render_html(
        {"x": [-120], "y": [50], "years": [2020, 2021], "values": values},
        [],
        {"type": "Polygon", "coordinates": []},
        "hash",
    )
    assert '"min":1.0,"max":3.0,"anomaly_limit":1.0' in document
    assert '"anomaly":[[[-1.0]],[[1.0]]]' in document
    assert '"anomaly":null,"min":0.0,"max":360.0' in document
    assert "<script src=" not in document


def test_supplemented_hour_keeps_height_static(tmp_path, monkeypatch) -> None:
    paths = []
    for year, shift in [(2020, -1), (2021, -1)]:
        start = pd.Timestamp(year, 1, 1, 8) + pd.Timedelta(hours=shift)
        end = pd.Timestamp(year + 1, 1, 1, 8) + pd.Timedelta(hours=shift)
        time = pd.date_range(start, end, freq="h", inclusive="left")
        ds = xr.Dataset(
            {
                name: (("time", "y", "x"), np.ones((len(time), 2, 2)), {"units": units})
                for name, units in EXPECTED_UNITS.items()
            },
            coords={"time": time, "y": [50.0, 51.0], "x": [-121.0, -120.0]},
        )
        ds["wnd_azimuth"] = ds["solar_azimuth"].copy()
        ds["height"] = xr.DataArray(np.full((2, 2), year), dims=("y", "x"))
        path = tmp_path / f"BC_{year}.nc"
        ds.to_netcdf(path)
        paths.append(path)
    boundary = tmp_path / "boundary.geojson"
    boundary.write_text(
        '{"type":"FeatureCollection","features":[{"type":"Feature","properties":{},'
        '"geometry":{"type":"Polygon","coordinates":[[[-122,49],[-119,49],'
        "[-119,52],[-122,52],[-122,49]]]}}]}"
    )
    monkeypatch.setattr(
        weather_map,
        "bc_cell_weights",
        lambda x, y, _: xr.DataArray(np.ones((2, 2)), coords={"y": y, "x": x}, dims=("y", "x")),
    )
    data, metadata, _ = weather_map.load_annual(paths, [2020, 2021], boundary)
    assert metadata[0]["supplemented_hours"] == 1
    assert metadata[1]["supplemented_hours"] == 0
    assert metadata[1]["missing_utc_hours"] == ["2022-01-01 07:00:00"]
    assert np.asarray(data["values"]["height"]).shape == (2, 2, 2)
    assert np.all(data["values"]["height"][0] == 2020)
    assert np.all(data["values"]["height"][1] == 2021)
