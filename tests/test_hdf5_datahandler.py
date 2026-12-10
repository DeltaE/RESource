"""Round-trip and update semantics of the HDF5 results store (``DataHandler``).

The store is the hand-off between pipeline steps, so these tests pin exactly what
survives a write/read cycle and what an "update" does. Toys use 2-3 rows.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from RESource.hdf5_handler import DataHandler


@pytest.fixture
def store(tmp_path):
    return DataHandler(tmp_path / "toy.h5")


def test_plain_dataframe_round_trip(store) -> None:
    """Toy: {cf: [0.2, 0.3]} written under 'cells' reads back identical."""
    frame = pd.DataFrame({"cf": [0.2, 0.3]}, index=["a", "b"])
    store.to_store(frame, "cells")
    pd.testing.assert_frame_equal(store.from_store("cells"), frame)


def test_geometry_round_trip_restores_shapely_objects(store) -> None:
    """Geometry is stored as WKT text and rebuilt into a GeoDataFrame on read."""
    gdf = gpd.GeoDataFrame({"cf": [0.2]}, geometry=[Point(1.5, 2.5)], crs="EPSG:4326")
    store.to_store(gdf, "cells")
    back = store.from_store("cells")
    assert isinstance(back, gpd.GeoDataFrame)
    assert back.geometry.iloc[0].equals(Point(1.5, 2.5))
    assert back.crs.to_epsg() == 4326


def test_missing_secondary_geometry_round_trips_as_missing(store) -> None:
    """Toy: a cell with no grid node in range (nearest_connection_point None or NaN) still saves."""
    gdf = gpd.GeoDataFrame(
        {"cf": [0.2, 0.3, 0.4], "nearest_connection_point": [float("nan"), Point(0, 0), None]},
        geometry=[Point(1, 1), Point(2, 2), Point(3, 3)],
        crs="EPSG:4326",
    )
    store.to_store(gdf, "cells")
    back = store.from_store("cells")
    # First row missing: the column must still be serialised (regression: MK wind, 2026-12-10).
    assert back["nearest_connection_point"].iloc[1].equals(Point(0, 0))
    assert back["nearest_connection_point"].iloc[[0, 2]].isna().all()
    store.to_store(gdf, "cells")  # second write merges into the stored text column
    assert store.from_store("cells")["nearest_connection_point"].iloc[1].equals(Point(0, 0))


def test_input_frame_is_not_mutated(store) -> None:
    """Writing serialises a copy; the caller's geometries stay shapely objects."""
    gdf = gpd.GeoDataFrame({"cf": [0.2]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    store.to_store(gdf, "cells")
    assert isinstance(gdf.geometry.iloc[0], Point)


def test_missing_key_returns_none(store) -> None:
    store.to_store(pd.DataFrame({"x": [1]}), "present")
    assert store.from_store("absent") is None


def test_non_dataframe_is_rejected(store) -> None:
    with pytest.raises(TypeError):
        store.to_store({"cf": [0.2]}, "cells")


def test_update_without_force_overwrites_existing_columns(store) -> None:
    """Toy: store cf=[0.2, 0.3]; re-save cf=[0.9, 0.9] plus a new column lcoe.

    The re-saved values win (no silently stale data) and lcoe is added.
    """
    store.to_store(pd.DataFrame({"cf": [0.2, 0.3]}), "cells")
    store.to_store(pd.DataFrame({"cf": [0.9, 0.9], "lcoe": [40.0, 50.0]}), "cells")
    back = store.from_store("cells")
    assert back["cf"].tolist() == [0.9, 0.9]
    assert back["lcoe"].tolist() == [40.0, 50.0]


def test_partial_update_keeps_untouched_rows_and_columns(store) -> None:
    """Toy: old rows a, b with cf and area; update only row b's cf and add row c.

    a keeps cf 0.2; b becomes 0.7; c is appended; area of c is NaN (never given).
    """
    store.to_store(pd.DataFrame({"cf": [0.2, 0.3], "area": [1.0, 2.0]}, index=["a", "b"]), "cells")
    store.to_store(pd.DataFrame({"cf": [0.7, 0.5]}, index=["b", "c"]), "cells")
    back = store.from_store("cells")
    assert list(back.index) == ["a", "b", "c"]
    assert back["cf"].tolist() == [0.2, 0.7, 0.5]
    assert back.loc["b", "area"] == 2.0
    assert pd.isna(back.loc["c", "area"])


def test_force_update_replaces_values(store) -> None:
    store.to_store(pd.DataFrame({"cf": [0.2, 0.3]}), "cells")
    store.to_store(pd.DataFrame({"cf": [0.9, 0.9]}), "cells", force_update=True)
    assert store.from_store("cells")["cf"].tolist() == [0.9, 0.9]


def test_update_aligns_new_columns_by_index(store) -> None:
    """New columns join on the index; rows missing from the update become NaN."""
    store.to_store(pd.DataFrame({"cf": [0.2, 0.3]}, index=["a", "b"]), "cells")
    store.to_store(pd.DataFrame({"lcoe": [50.0]}, index=["b"]), "cells")
    back = store.from_store("cells")
    assert pd.isna(back.loc["a", "lcoe"])
    assert back.loc["b", "lcoe"] == 50.0


def test_projected_crs_survives_round_trip(store) -> None:
    """Toy: a point in UTM 10N (EPSG:32610) should read back as EPSG:32610."""
    gdf = gpd.GeoDataFrame({"cf": [0.2]}, geometry=[Point(500000, 5500000)], crs="EPSG:32610")
    store.to_store(gdf, "cells")
    assert store.from_store("cells").crs.to_epsg() == 32610


def test_crs_is_kept_when_update_has_no_geometry(store) -> None:
    """Adding a plain column to a projected GeoDataFrame keeps its CRS."""
    gdf = gpd.GeoDataFrame({"cf": [0.2]}, geometry=[Point(500000, 5500000)], crs="EPSG:32610")
    store.to_store(gdf, "cells")
    store.to_store(pd.DataFrame({"lcoe": [40.0]}), "cells")
    back = store.from_store("cells")
    assert back.crs.to_epsg() == 32610
    assert back["lcoe"].tolist() == [40.0]


def test_legacy_table_without_crs_reads_as_wgs84(tmp_path) -> None:
    """Stores written before CRS was recorded were always lon/lat (EPSG:4326)."""
    path = tmp_path / "legacy.h5"
    pd.DataFrame({"geometry": ["POINT (1 2)"]}).to_hdf(path, key="cells")
    assert DataHandler(path).from_store("cells").crs.to_epsg() == 4326


def test_every_geometry_column_is_rebuilt(store) -> None:
    """Both 'geometry' and 'nearest_connection_point' come back as shapely objects."""
    gdf = gpd.GeoDataFrame(
        {"nearest_connection_point": [Point(3, 4)]}, geometry=[Point(1, 2)], crs="EPSG:4326"
    )
    store.to_store(gdf, "cells")
    back = store.from_store("cells")
    assert back["nearest_connection_point"].iloc[0].equals(Point(3, 4))


def test_timeseries_key_returns_data(store) -> None:
    """Regression: reading the 'timeseries' key used to return None."""
    store.to_store(pd.DataFrame({"cf": [0.1, 0.2]}), "timeseries")
    assert store.from_store("timeseries")["cf"].tolist() == [0.1, 0.2]


def test_metadata_round_trip(store) -> None:
    """Toy: provenance dict with a float, a string and a nested dict."""
    store.to_store(pd.DataFrame({"x": [1]}), "cells")
    meta = {"capacity_haircut": {"solar": 0.8}, "source": "toy", "year": 2024}
    store.set_metadata(meta)
    assert store.get_metadata("source") == "toy"
    assert store.get_metadata("capacity_haircut") == {"solar": 0.8}
    assert store.get_metadata("year") == 2024
