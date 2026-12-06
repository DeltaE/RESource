"""Land availability, developable area and capacity aggregation (``CellCapacityProcessor``).

The chain is:
    atlite availability (share of the FULL ERA5 cell)
      -> developable km2 of the clipped piece
      -> potential capacity (MW) = developable km2 x land-use intensity (MW/km2)
      -> sums per admin unit, then GW and availability %.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from RESource.CellCapacityProcessor import (
    add_aggregated_capacity_derived_metrics,
    add_land_availability_pct,
    build_region_aggregated_capacity,
    get_sub_nationally_aggregated_capacity,
    rescale_availability_to_piece,
)
from RESource.hdf5_handler import DataHandler

# --- availability -> developable area ------------------------------------------------


def test_availability_is_rescaled_from_full_cell_to_piece() -> None:
    """Toy: 100 km2 ERA5 cell split by a border, piece of 40 km2 on our side.

    atlite reports 0.2 (= 20 km2 eligible / 100 km2 full cell). The developable area
    is 20 km2, which is 50 % of the 40 km2 piece, not 20 %.
    """
    share, developable = rescale_availability_to_piece([0.2], [40.0], [100.0])
    assert developable.iloc[0] == pytest.approx(20.0)
    assert share.iloc[0] == pytest.approx(0.5)


def test_developable_area_is_capped_at_piece_area() -> None:
    """Raster rounding at the cut: 0.5 x 100 = 50 km2 > 30 km2 piece, capped to 30."""
    share, developable = rescale_availability_to_piece([0.5], [30.0], [100.0])
    assert developable.iloc[0] == 30.0
    assert share.iloc[0] == 1.0


@pytest.mark.parametrize(
    ("avail", "piece", "share", "developable"),
    [
        (None, 10.0, 0.0, 0.0),  # missing availability means none
        (-0.1, 10.0, 0.0, 0.0),  # negative noise is clipped to 0
        (0.1, 0.0, 0.0, 0.0),  # zero-area sliver: no division by zero
    ],
)
def test_availability_edge_cases(avail, piece, share, developable) -> None:
    s, d = rescale_availability_to_piece([avail], [piece], [100.0])
    assert s.iloc[0] == share
    assert d.iloc[0] == developable


def test_land_availability_pct_only_for_present_resources() -> None:
    """Toy: solar ratio 0.25 gives 25 %; no wind column, so no wind % column."""
    out = add_land_availability_pct(pd.DataFrame({"LandAvailability_ERA5_solar": [0.25]}))
    assert out["LandAvailability_ERA5_solar_pct"].tolist() == [25.0]
    assert "LandAvailability_ERA5_wind_pct" not in out


# --- aggregation by admin unit -------------------------------------------------------


def _cells() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "District": ["A", "A", "B", None],
            "potential_capacity_solar": [100.4, 200.4, 50.0, 999.0],
            "potential_capacity_wind": [10.0, "bad", 5.0, 999.0],
            "geom_area_km2": [10.0, 20.0, 40.0, 1.0],
            "Developable_area_solar": [2.0, 4.0, 10.0, 1.0],
        },
        geometry=[Point(i, i) for i in range(4)],
        crs="EPSG:4326",
    )


def test_aggregation_sums_per_unit_and_drops_untagged_cells() -> None:
    """Toy: A = 100.4 + 200.4 = 300.8 MW, rounded to 301; the untagged cell is dropped.

    The non-numeric wind value 'bad' counts as 0 MW.
    """
    out = get_sub_nationally_aggregated_capacity(_cells(), "District").set_index("District")
    assert out.loc["A", "potential_capacity_solar"] == 301
    assert out.loc["A", "potential_capacity_wind"] == 10
    assert out.loc["B", "geom_area_km2"] == 40
    assert list(out.index) == ["A", "B"]


def test_aggregation_rejects_missing_group_or_columns() -> None:
    with pytest.raises(ValueError, match="Grouping column"):
        get_sub_nationally_aggregated_capacity(_cells(), "Province")
    with pytest.raises(ValueError, match="Missing required columns"):
        get_sub_nationally_aggregated_capacity(_cells().drop(columns="geom_area_km2"), "District")
    with pytest.raises(TypeError):
        get_sub_nationally_aggregated_capacity(pd.DataFrame(_cells()), "District")


def test_derived_metrics_gw_and_availability_pct() -> None:
    """Toy: 1500 MW gives 1.5 GW; 6 km2 developable of 30 km2 gives 20 %."""
    table = pd.DataFrame(
        {"potential_capacity_solar": [1500], "Developable_area_solar": [6.0], "geom_area_km2": [30]}
    )
    out = add_aggregated_capacity_derived_metrics(table)
    assert out["potential_capacity_solar_GW"].iloc[0] == 1.5
    assert out["Availability_solar_pct"].iloc[0] == pytest.approx(20.0)
    assert "potential_capacity_wind_GW" not in out


def test_region_aggregation_skips_store_without_cells(tmp_path) -> None:
    """Regression: a store without 'cells' used to crash instead of being skipped."""
    path = tmp_path / "store.h5"
    DataHandler(path).to_store(pd.DataFrame({"x": [1]}), "other")
    config = {"admin_boundary": {"GADM": {"datafield_mapping": {"NAME_2": "District"}}}}
    assert build_region_aggregated_capacity(path, config, "XX") is None


def test_region_aggregation_writes_store_key(tmp_path) -> None:
    path = tmp_path / "store.h5"
    DataHandler(path).to_store(_cells().drop(columns="potential_capacity_wind"), "cells")
    config = {"admin_boundary": {"GADM": {"datafield_mapping": {"NAME_2": "District"}}}}
    out = build_region_aggregated_capacity(path, config, "XX")
    stored = DataHandler(path).from_store("aggregated/capacity")
    assert stored["potential_capacity_solar"].tolist() == out["potential_capacity_solar"].tolist()
    assert stored["potential_capacity_solar_GW"].tolist() == [0.301, 0.05]
