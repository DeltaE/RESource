"""``admin_boundary.GADM.remove_areas`` takes wrongly assigned areas out of a region."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from RESource.boundaries import remove_areas


@pytest.fixture
def region():
    return gpd.GeoDataFrame(
        {"Region": ["mainland", "coast", "island"]},
        geometry=[box(0, 0, 2, 2), box(2, 0, 3, 1).union(box(5, 0, 6, 1)), box(8, 0, 9, 1)],
        crs="EPSG:4326",
    )


def test_islands_are_removed_and_the_rest_is_unchanged(region, tmp_path):
    path = tmp_path / "islands.parquet"
    islands = gpd.GeoDataFrame(geometry=[box(5, 0, 6, 1), box(8, 0, 9, 1)], crs="EPSG:4326")
    islands.to_crs("EPSG:3857").to_parquet(path)

    kept = remove_areas(region, path)

    assert kept["Region"].tolist() == ["mainland", "coast"]
    assert kept.geometry.iloc[0].equals(box(0, 0, 2, 2))
    assert kept.geometry.iloc[1].area == pytest.approx(1.0)
    assert kept.crs == region.crs and len(region) == 3


def test_missing_file_and_no_overlap_stop_the_run(region, tmp_path):
    with pytest.raises(FileNotFoundError, match="remove_areas"):
        remove_areas(region, tmp_path / "missing.parquet")
    path = tmp_path / "elsewhere.parquet"
    gpd.GeoDataFrame(geometry=[box(50, 50, 51, 51)], crs="EPSG:4326").to_parquet(path)
    with pytest.raises(ValueError, match="does not overlap"):
        remove_areas(region, path)
