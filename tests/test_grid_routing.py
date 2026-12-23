"""Least-cost grid routing (``RESource.grid_routing``) on toy rasters."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import LineString

from RESource.grid_routing import (
    RoutingConfig,
    Surface,
    route_field,
    screening_lcoe,
    select_targets,
    trace,
)

RES = 1000.0  # 1 km pixels


def _surface(friction: np.ndarray) -> Surface:
    return Surface(
        friction=friction, transform=rasterio.Affine(RES, 0, 0, 0, -RES, 0), crs="EPSG:3035"
    )


def test_open_land_cost_equals_straight_length() -> None:
    """Uniform friction 1: a route 5 pixels east costs 5 km."""
    s = _surface(np.ones((3, 7)))
    seeds = np.zeros((3, 7), int)
    seeds[1, 6] = 1
    f = route_field(s, seeds, RES)
    assert f.cost_m[1 * 7 + 1] == pytest.approx(5000.0)


def test_route_detours_around_a_barrier() -> None:
    """A wall of nan (impassable) between start and grid forces a longer path."""
    fr = np.ones((5, 5))
    fr[0:4, 2] = np.nan  # wall with a gap in the bottom row
    s = _surface(fr)
    seeds = np.zeros((5, 5), int)
    seeds[0, 4] = 1
    f = route_field(s, seeds, RES)
    start = 0 * 5 + 0
    assert f.cost_m[start] > 4000.0  # straight would be 4 km
    path = trace(f.predecessors, start)
    rows = np.array(path) // 5
    assert rows.max() == 4  # went through the gap


def test_high_friction_moves_the_connection_to_a_farther_node() -> None:
    """Near node behind water (friction 10) loses to a farther node over open land."""
    fr = np.ones((1, 9))
    fr[0, 1:3] = 10.0
    s = _surface(fr)
    seeds = np.zeros((1, 9), int)
    seeds[0, 0] = 1  # 3 px west, across water
    seeds[0, 8] = 2  # 5 px east, open land
    f = route_field(s, seeds, RES)
    assert seeds.flat[trace(f.predecessors, 3)[-1]] == 2


def test_tap_cost_sends_the_route_to_a_farther_substation() -> None:
    """A line 1 km away with a 10 km-equivalent tap loses to a substation 4 km away."""
    s = _surface(np.ones((1, 9)))
    seeds = np.zeros((1, 9), int)
    seeds[0, 2] = 1  # line pixel, 1 px from the start
    seeds[0, 7] = 2  # substation pixel, 4 px from the start
    tap = np.where(seeds == 1, 10_000.0, 0.0)
    start = 3
    assert seeds.flat[trace(route_field(s, seeds, RES).predecessors, start)[-1]] == 1
    f = route_field(s, seeds, RES, tap)
    assert seeds.flat[trace(f.predecessors, start)[-1]] == 2
    assert f.cost_m[start] == pytest.approx(4000.0, abs=1e-3)


def test_select_targets_reads_kv_and_volts() -> None:
    g = gpd.GeoDataFrame(
        {
            "power": ["line", "line", "minor_line", "substation"],
            "voltage": [110000, 400, 110000, 0],
        },
        geometry=[LineString([(0, 0), (1, 1)])] * 4,
        crs="EPSG:4326",
    )
    t = select_targets(g, RoutingConfig())
    assert list(t["power"]) == ["line", "line", "substation"]
    assert t["voltage_v"].iloc[1] == 400_000


def test_screening_lcoe_matches_normalized_formula() -> None:
    """Hand check of the 100 MW typical-build screening LCOE."""
    cells = pd.DataFrame(
        {
            "potential_capacity_wind": [50.0],
            "wind_CF_mean": [0.3],
            "grid_connection_cost_per_km_wind": [2.6],
            "tx_line_rebuild_cost_wind": [0.56],
            "capex_wind": [1.5],
            "fom_wind": [0.04],
            "vom_wind": [0.0],
            "Operational_life_wind": [20],
        }
    )
    cfg = RoutingConfig(discount_rate=0.07)
    lcoe, grid = screening_lcoe(cells, "wind", pd.Series([10.0]), cfg)
    crf = 0.07 * 1.07**20 / (1.07**20 - 1)
    capex = 1.5 + (10 * 2.6 + 0.56) / 100
    expected = (capex * crf + 0.04) / (8760 * 0.3) * 1e6
    assert lcoe.iloc[0] == pytest.approx(expected)
    assert grid.iloc[0] == pytest.approx(26.56)


def test_multi_circuit_voltage_uses_highest() -> None:
    g = gpd.GeoDataFrame(
        {"power": ["line", "line", "line"], "voltage": ["69000;69000", "230000;138000", None]},
        geometry=[LineString([(0, 0), (1, 1)])] * 3,
        crs="EPSG:4326",
    )
    t = select_targets(g, RoutingConfig())
    assert list(t["voltage_v"]) == [230_000]


@pytest.mark.parametrize(("grade", "expected"), [(0.01, 1.0), (0.05, 1.40), (0.20, 1.75)])
def test_slope_multiplier_classes_a_tilted_plane(tmp_path, grade, expected) -> None:
    """A plane rising `grade` m per m eastward maps to the B&V slope class."""
    from RESource.grid_routing import slope_multiplier

    n, res = 200, 100.0  # 20 km DEM at 100 m
    x = np.arange(n) * res
    z = np.tile(grade * x, (n, 1)).astype("float32")
    dem = tmp_path / "dem.tif"
    t = rasterio.Affine(res, 0, 0, 0, -res, n * res)
    with rasterio.open(
        dem,
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=1,
        dtype="float32",
        crs="EPSG:3035",
        transform=t,
    ) as dst:
        dst.write(z, 1)
    # 1 km analysis grid inside the DEM (away from the edges)
    at = rasterio.Affine(1000, 0, 2000, 0, -1000, n * res - 2000)
    m = slope_multiplier(dem, at, "EPSG:3035", (10, 10), RoutingConfig())
    assert np.allclose(m[1:-1, 1:-1], expected)


def test_store_without_voltage_keeps_substations_only(tmp_path) -> None:
    """A store whose OSM lines carry no voltage tag (Bangladesh) routes to substations."""
    from shapely.geometry import Point

    from RESource.grid_routing import read_store

    cells = pd.DataFrame({"x": [0.0], "y": [0.0], "geometry": [Point(0, 0).wkt]}, index=["c"])
    lines = pd.DataFrame(
        {
            "power": ["line", "substation"],
            "geometry": [LineString([(0, 0), (1, 1)]).wkt, Point(1, 1).wkt],
        }
    )
    store = tmp_path / "s.h5"
    with pd.HDFStore(store, "w") as s:
        s["cells"], s["lines"] = cells, lines
    _, grid = read_store(store)
    assert list(select_targets(grid, RoutingConfig())["power"]) == ["substation"]


def test_worldcover_friction_uses_bv_values() -> None:
    from RESource.grid_routing import BV_TERRAIN, BV_WORLDCOVER_FRICTION

    assert BV_WORLDCOVER_FRICTION[40] == BV_TERRAIN["farmland"]
    assert BV_WORLDCOVER_FRICTION[10] == BV_TERRAIN["forested"]
    assert set(BV_WORLDCOVER_FRICTION) == {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def test_can_land_cover_water_uses_revx_value():
    """Canada Land Cover water (18) takes NREL reVX WATER_MULT = 10; snow and ice stay 10."""
    from RESource import grid_routing as gr

    assert gr.BV_CAN_LC_FRICTION[18] == pytest.approx(10.0)
    assert gr.BV_CAN_LC_FRICTION[19] == pytest.approx(10.0)
