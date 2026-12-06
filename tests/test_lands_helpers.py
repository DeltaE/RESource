"""Exclusion-layer helpers in ``RESource.lands``: buffers, uint8 class rasters, point sampling."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from RESource.lands import (
    _to_uint8_classes,
    apply_buffer_to_vector,
    assign_raster_class_to_points,
    ensure_uint8_raster,
)

UTM10 = "EPSG:32610"  # metres, used as the analysis CRS in these toys

# --- vector buffers ------------------------------------------------------------------


def test_buffer_area_matches_rounded_square() -> None:
    """Toy: 1 km x 1 km airport with a 100 m buffer.

    Buffered area = 1.2 x 1.2 km minus the four square corners plus four quarter
    circles: 1.44 - (4 - pi) x 0.1^2 = 1.4314 km2. A feature type missing from the
    mapping gets 0 m.
    """
    gdf = gpd.GeoDataFrame(
        {"aeroway": ["aerodrome", "helipad"]},
        geometry=[box(500000, 5500000, 501000, 5501000), box(510000, 5500000, 511000, 5501000)],
        crs=UTM10,
    )
    buffered, table = apply_buffer_to_vector(gdf, UTM10, "EPSG:4326", {"aerodrome": 100}, "aeroway")
    assert table.loc["aerodrome", "original_area_km2"] == pytest.approx(1.0)
    assert table.loc["aerodrome", "buffered_area_km2"] == pytest.approx(
        1.44 - (4 - math.pi) * 0.01, abs=2e-4
    )
    assert table.loc["helipad", "delta_km2"] == pytest.approx(0.0)
    assert buffered.crs.to_epsg() == 4326
    assert buffered["buffer_applied_m"].tolist() == [100, 0]


# --- uint8 class rasters -------------------------------------------------------------


def test_nodata_becomes_255_not_a_valid_class() -> None:
    """Regression toy: int16 raster [[1, -9999], [3, 4]] with nodata -9999.

    The old astype(uint8) turned -9999 into class 241. It must become 255 (nodata).
    """
    raw = np.ma.masked_equal(np.array([[1, -9999], [3, 4]], dtype=np.int16), -9999)
    assert _to_uint8_classes(raw).tolist() == [[1, 255], [3, 4]]


@pytest.mark.parametrize("bad", [300, -2, 2.5])
def test_out_of_range_or_fractional_codes_are_rejected(bad) -> None:
    """300 would wrap to 44 and -2 to 254; 2.5 is not a class code."""
    with pytest.raises(ValueError):
        _to_uint8_classes(np.ma.array([[1, bad]]))


def test_ensure_uint8_raster_writes_converted_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("RESource.utility.repository_temp_directory", lambda _name: tmp_path)
    src = tmp_path / "classes.tif"
    profile = dict(
        driver="GTiff",
        width=2,
        height=1,
        count=1,
        dtype="int16",
        nodata=-9999,
        crs="EPSG:4326",
        transform=from_origin(0, 1, 1, 1),
    )
    with rasterio.open(src, "w", **profile) as dst:
        dst.write(np.array([[7, -9999]], dtype=np.int16), 1)
    out = ensure_uint8_raster(src)
    with rasterio.open(out) as converted:
        assert converted.dtypes[0] == "uint8"
        assert converted.nodata == 255
        assert converted.read(1).tolist() == [[7, 255]]


def test_uint8_raster_is_left_untouched(tmp_path) -> None:
    src = tmp_path / "ok.tif"
    profile = dict(
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="uint8",
        nodata=255,
        crs="EPSG:4326",
        transform=from_origin(0, 1, 1, 1),
    )
    with rasterio.open(src, "w", **profile) as dst:
        dst.write(np.array([[3]], dtype=np.uint8), 1)
    assert ensure_uint8_raster(src) == src


# --- sampling classes at points ------------------------------------------------------


@pytest.fixture
def landcover() -> xr.DataArray:
    """2 x 2 land-cover raster, 1 deg pixels centred on x=[0.5, 1.5], y=[1.5, 0.5]."""
    return xr.DataArray(
        np.array([[10.0, 20.0], [30.0, np.nan]]),
        dims=("y", "x"),
        coords={"y": [1.5, 0.5], "x": [0.5, 1.5]},
    )


def test_points_take_the_class_of_their_pixel(landcover) -> None:
    pts = gpd.GeoDataFrame(geometry=[Point(0.2, 1.8), Point(1.9, 1.1)], crs="EPSG:4326")
    out, summary = assign_raster_class_to_points(
        pts, landcover, raster_crs="EPSG:4326", class_col_name="lc"
    )
    assert out["lc_class"].tolist() == [10, 20]
    assert summary is None  # no legend / resource column given


def test_point_outside_raster_or_on_nodata_gets_no_class(landcover) -> None:
    """Regression: a point 5 deg away used to take the nearest edge pixel's class."""
    pts = gpd.GeoDataFrame(geometry=[Point(5.0, 0.5), Point(1.5, 0.5)], crs="EPSG:4326")
    out, _ = assign_raster_class_to_points(
        pts, landcover, raster_crs="EPSG:4326", class_col_name="lc"
    )
    assert out["lc_class"].isna().all()


def test_legend_and_site_count_summary(landcover) -> None:
    pts = gpd.GeoDataFrame(
        {"tech": ["wind", "solar", "wind"]},
        geometry=[Point(0.5, 1.5), Point(0.5, 1.5), Point(0.5, 0.5)],
        crs="EPSG:4326",
    )
    legend = pd.DataFrame(
        {"class": [10, 30], "description": ["Forest", "Grass"], "color": ["#0a0", "#ff0"]}
    )
    out, summary = assign_raster_class_to_points(
        pts, landcover, legend, "EPSG:4326", "lc", resource_type_col_name="tech"
    )
    assert out["lc_description"].tolist() == ["Forest", "Forest", "Grass"]
    forest = summary.set_index("lc_description").loc["Forest"]
    assert (forest["SiteCount_solar"], forest["SiteCount_wind"]) == (1, 1)
