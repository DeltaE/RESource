"""Tests for regional raster output locations."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from RESource.lands import clip_to_boundary_and_resample_raster


def test_clip_can_use_separate_output_directory(tmp_path):
    source = tmp_path / "source.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=4,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:3035",
        transform=from_origin(0, 200, 100, 100),
        nodata=255,
    ) as dst:
        dst.write(np.arange(8, dtype="uint8").reshape(2, 4), 1)

    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 400, 200)], crs="EPSG:3035")
    output = clip_to_boundary_and_resample_raster(
        {},
        "region",
        boundary,
        CRS_meters="EPSG:3035",
        source_raster_path=source,
        output_dir=tmp_path / "run",
    )
    assert output == tmp_path / "run/source_clipped_region.tif"
    assert output.is_file()
    assert not (tmp_path / "source_clipped_region.tif").exists()
    with rasterio.open(output) as result:
        np.testing.assert_array_equal(result.read(1), np.arange(8).reshape(2, 4))


def _write(path, crs, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=255,
    ) as dst:
        dst.write(np.ones((4, 4), dtype="uint8"), 1)


def test_clip_requires_projected_crs(tmp_path):
    source = tmp_path / "source.tif"
    _write(source, "EPSG:3035", from_origin(0, 400, 100, 100))
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 400, 400)], crs="EPSG:3035")
    with pytest.raises(ValueError, match="CRS_meters is required"):
        clip_to_boundary_and_resample_raster({}, "region", boundary, source_raster_path=source)


def test_clip_reprojects_to_requested_crs(tmp_path):
    # A raster in another projected CRS must come out in the requested regional CRS.
    source = tmp_path / "source.tif"
    _write(source, "EPSG:32634", from_origin(400_000, 4_600_400, 100, 100))
    boundary = gpd.GeoDataFrame(
        geometry=[box(400_000, 4_600_000, 400_400, 4_600_400)], crs="EPSG:32634"
    )
    output = clip_to_boundary_and_resample_raster(
        {},
        "region",
        boundary,
        CRS_meters="EPSG:3035",
        source_raster_path=source,
    )
    with rasterio.open(output) as result:
        assert result.crs.to_epsg() == 3035


def test_clip_made_in_another_crs_is_rebuilt_and_kept(tmp_path):
    """The region's CRS changed: the old file stays untouched, a new one is built once."""
    source = tmp_path / "source.tif"
    _write(source, "EPSG:32634", from_origin(400_000, 4_600_400, 100, 100))
    boundary = gpd.GeoDataFrame(
        geometry=[box(400_000, 4_600_000, 400_400, 4_600_400)], crs="EPSG:32634"
    )

    def clip(crs):
        return clip_to_boundary_and_resample_raster(
            {}, "region", boundary, CRS_meters=crs, source_raster_path=source
        )

    old = clip("EPSG:3035")
    before = old.read_bytes()
    new = clip("ESRI:102013")
    assert new != old and "ESRI102013" in new.name
    assert old.read_bytes() == before
    with rasterio.open(new) as result:
        assert result.crs == rasterio.crs.CRS.from_user_input("ESRI:102013")
    assert clip("EPSG:3035") == old  # the matching file is still the one in use
    # a finished file is reused, not rebuilt
    ready = tmp_path / "source_clipped_region_100m.tif"
    _write(ready, "EPSG:3035", from_origin(0, 400, 100, 100))
    stamp = ready.stat().st_mtime_ns
    assert clip("EPSG:3035") == ready and ready.stat().st_mtime_ns == stamp
    assert clip("ESRI:102013") != ready
