"""GWA values for cells that contain no GWA pixel centre (``RESource.gwa``).

A regional boundary can cut an ERA5 cell to a sliver smaller than one GWA pixel. Such a
cell used to get NaN GWA values; it now takes the value at its representative point.
Toys use a 4 x 4 raster of 1-degree pixels over x 0..4, y 0..4 (value = 10 * row + col).
"""

from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from RESource.gwa import GWACells, sample_rasters_at_points


@pytest.fixture
def raster(tmp_path):
    """4 x 4 north-up raster; pixel (row r, col c) = 10 r + c; pixel (row 3, col 3) is nodata."""
    data = (10 * np.arange(4)[:, None] + np.arange(4)[None, :]).astype("float32")
    data[3, 3] = -9999
    path = tmp_path / "toy.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0, 4, 1, 1),
        nodata=-9999,
    ) as dst:
        dst.write(data, 1)
    return path


def test_sample_reads_pixel_containing_point(raster) -> None:
    """Toy: (0.5, 3.5) is row 0 col 0 -> 0; (2.2, 1.7) is row 2 col 2 -> 22."""
    pts = gpd.GeoSeries([Point(0.5, 3.5), Point(2.2, 1.7)], index=["a", "b"], crs="EPSG:4326")
    out = sample_rasters_at_points({"windspeed_gwa": raster}, pts)
    assert out["windspeed_gwa"].tolist() == [0.0, 22.0]


def test_sample_nodata_and_outside_give_nan(raster) -> None:
    pts = gpd.GeoSeries(
        [Point(3.5, 0.5), Point(9, 9)], index=["nodata", "outside"], crs="EPSG:4326"
    )
    assert sample_rasters_at_points({"w": raster}, pts)["w"].isna().all()


class _Store:
    """Stand-in for DataHandler: holds one 'cells' table and records partial writes."""

    def __init__(self, cells: pd.DataFrame) -> None:
        self.cells = cells
        self.writes: list[pd.DataFrame] = []

    def from_store(self, key: str) -> pd.DataFrame:
        return self.cells.copy()

    def to_store(self, data: pd.DataFrame, key: str) -> None:
        self.writes.append(data)


def _processor(raster, cells: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        gwa_rasters={"windspeed_gwa": "toy.tif"},
        datahandler=_Store(cells),
        crs_d="EPSG:4326",
        get_regional_raster_path=lambda key: raster,
    )


def test_sliver_without_value_takes_representative_point(raster) -> None:
    """Toy: sliver box(2.1, 1.1, 2.2, 1.9) lies in pixel row 2 col 2 -> 22; the full cell keeps 5."""
    cells = pd.DataFrame(
        {
            "geometry": [box(0, 3, 1, 4).wkt, box(2.1, 1.1, 2.2, 1.9).wkt],
            "windspeed_gwa": [5.0, np.nan],
            "x": [0.5, 2.15],
        },
        index=["full", "sliver"],
    )
    proc = _processor(raster, cells)
    filled = GWACells.fill_gwa_for_cells_without_points(proc)
    assert filled.index.tolist() == ["sliver"]
    assert filled.loc["sliver", "windspeed_gwa"] == 22.0
    written = proc.datahandler.writes[-1]
    assert list(written.columns) == ["windspeed_gwa"], "only GWA columns may be written"


def test_no_write_when_every_cell_has_a_value(raster) -> None:
    cells = pd.DataFrame({"geometry": [box(0, 3, 1, 4).wkt], "windspeed_gwa": [5.0]}, index=["c"])
    proc = _processor(raster, cells)
    assert GWACells.fill_gwa_for_cells_without_points(proc).empty
    assert proc.datahandler.writes == []
