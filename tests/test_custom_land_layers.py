"""Tests for config-driven custom land layers (tiles, reclass, archives, flags, buffers)."""

from __future__ import annotations

import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from RESource import eu_dem_pipeline as tiles_io
from RESource import lands
from RESource.land_analytics import class_share_by_cell


def test_reclassify_bins_nodata_and_first_match():
    vals = np.array([[0, 1, 2], [3, np.nan, 9]], dtype="float64")
    out = lands.reclassify(vals, [[0, 2, 1], [2, None, 2]], nodata=9)
    assert out.tolist() == [[1, 1, 2], [2, 255, 255]]


def test_reclassify_rejects_reserved_class():
    with pytest.raises(ValueError):
        lands.reclassify(np.zeros(2), [[0, 1, 255]])


@pytest.mark.parametrize(
    ("value", "res", "expected"),
    [
        (None, "wind", 0.0),
        (150, "solar", 150.0),
        ({"wind": 139}, "wind", 139.0),
        ({"wind": 139}, "solar", 0.0),
    ],
)
def test_resolve_buffer(value, res, expected):
    assert lands.resolve_buffer(value, res) == expected


def test_applies_to_and_role():
    assert lands.layer_applies_to({}, "solar")
    assert not lands.layer_applies_to({"resources": ["wind"]}, "solar")
    assert lands.is_flag_layer({"role": "flag"}) and not lands.is_flag_layer({})
    with pytest.raises(ValueError):
        lands.is_flag_layer({"role": "maybe"})


def test_raster_buffer_reads_gaez_nesting_and_skips_inclusion():
    gaez = {"class_exclusion": {"wind": [1], "buffer": {"wind": 300}}}
    assert lands._raster_buffer(gaez, "wind") == 300
    assert lands._raster_buffer({"class_inclusion": {"wind": [1]}, "buffer": 300}, "wind") == 0


def _tile(path, origin_x, values):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(origin_x, 2, 1, 1),
        nodata=-1,
    ) as dst:
        dst.write(np.asarray(values, dtype="float32"), 1)


@pytest.mark.parametrize("gdal", [True, False])
def test_tiles_are_mosaicked_over_region_and_reclassified(tmp_path, monkeypatch, gdal):
    if gdal and not tiles_io._have_gdal_cli():
        pytest.skip("GDAL CLI not installed")
    monkeypatch.setattr(tiles_io, "_have_gdal_cli", lambda: gdal)
    tdir = tmp_path / "tiles"
    tdir.mkdir()
    _tile(tdir / "a.tif", 0, [[0, 1], [2, 3]])
    _tile(tdir / "b.tif", 2, [[3, -1], [1, 0]])
    cfg = {
        "name": "t",
        "root": str(tmp_path),
        "raster": "out.tif",
        "tiles": [{"url": "http://x/1", "file": "a.tif"}, {"url": "http://x/2", "file": "b.tif"}],
        "bbox_pad": 0,
        "reclass": [[0, 2, 1], [2, None, 2]],
    }
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 3, 2)], crs=4326)
    path = lands.prepare_custom_raster_source(cfg, boundary, "R1")
    assert path.name == "out_R1_classes.tif"
    with rasterio.open(path) as src:
        assert src.nodata == 255
        assert src.read(1).tolist() == [[1, 1, 2], [2, 2, 1]]


def test_vector_archive_with_nested_zips_is_built(tmp_path, monkeypatch):
    gdf = gpd.GeoDataFrame(
        {"STATUS": ["Designated", "Proposed"]},
        geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)],
        crs=4326,
    )
    part = tmp_path / "part"
    part.mkdir()
    gdf.to_file(part / "X_polygons.shp")
    root = tmp_path / "root"
    root.mkdir()
    inner = tmp_path / "X_shp_0.zip"
    with zipfile.ZipFile(inner, "w") as z:
        for f in part.iterdir():
            z.write(f, f.name)
    with zipfile.ZipFile(root / "X_shp.zip", "w") as z:
        z.write(inner, inner.name)
    cfg = {
        "name": "w",
        "root": str(root),
        "parquet": "w.parquet",
        "source": "https://example.org/X_shp.zip",
        "archive_glob": "*polygons.shp",
        "where": "STATUS == 'Designated'",
    }
    out = lands.load_custom_vector_layer(cfg)
    assert (root / "w.parquet").exists()
    assert len(out["gdf"]) == 1 and out["stepwise_plot_title"] == "Excluding w"


def test_class_share_by_cell(tmp_path):
    p = tmp_path / "c.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 2, 1, 1),
        nodata=255,
    ) as dst:
        dst.write(np.array([[1, 2], [255, 2]], dtype="uint8"), 1)
    cells = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2), box(10, 10, 11, 11)], crs=3857)
    s = class_share_by_cell(p, cells, [2])
    assert s.iloc[0] == pytest.approx(2 / 3)
    assert np.isnan(s.iloc[1])


def test_clip_repairs_invalid_boundary(tmp_path):
    """A self-intersecting boundary must be repaired, not silently dropped."""
    from shapely.geometry import Polygon

    p = tmp_path / "r.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint8",
        crs="EPSG:32646",
        transform=from_origin(0, 10, 1, 1),
        nodata=0,
    ) as dst:
        dst.write(np.full((10, 10), 7, dtype="uint8"), 1)
    bowtie = Polygon([(1, 1), (9, 9), (9, 1), (1, 9)])  # invalid
    boundary = gpd.GeoDataFrame(geometry=[bowtie], crs="EPSG:32646")
    out = lands.clip_to_boundary_and_resample_raster(
        {"root": str(tmp_path), "raster": "r.tif"},
        "X",
        boundary,
        CRS_meters="EPSG:32646",
        target_res_meters=1,
    )
    with rasterio.open(out) as src:
        assert (src.read(1) == 7).any()
