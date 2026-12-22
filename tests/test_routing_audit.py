"""Routing audit: known answers on a 5 x 5 surface, and planted errors that must be found."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString

from RESource.grid_routing import Surface
from RESource.routing_audit import _encode, expected_table, price_routes, run_checks

CRS, RES = "EPSG:32633", 1000.0


def _setup():
    """A 4 km route along the middle row; its last two pixels cost 5, inside overlay 1."""
    friction = np.ones((5, 5))
    friction[2, 3:] = 5
    surface = Surface(friction, from_origin(500_000, 5_005_000, RES, RES), CRS)
    classes = np.full((5, 5), 15)
    layers = np.where(friction == 5, 1, 0)
    line = LineString([(500_500 + 1000 * i, 5_002_500) for i in range(5)])
    routes = gpd.GeoDataFrame({"cell": ["a"]}, geometry=[line], crs=CRS)
    seeds = np.zeros((5, 5), int)
    seeds[2, 4] = 8  # target_id 7
    # steps: 1 + 1 + (1 + 5) / 2 + 5 = 10 km-equivalents
    table = pd.DataFrame(
        {
            "routed_length_km": [4.0], "routed_cost_equiv_km": [10.0], "straight_km": [4.0],
            "snap_km": [0.0], "routed_target_id": [7],
        },
        index=pd.Index(["a"], name="cell"),
    )  # fmt: skip
    return surface, classes, layers, routes, seeds, table


def _status(surface, classes, layers, routes, seeds, table, counts=()):
    total, _ = price_routes(routes, surface, classes, layers, RES)
    meta = {"config": {"resolution_m": RES}}
    checks = run_checks(table, total, seeds, list(counts), meta, 0, (RES, RES))
    return {c["id"]: c["status"] for c in checks}


def test_route_price_and_its_split_match_the_hand_calculation() -> None:
    surface, classes, layers, routes, _, table = _setup()
    total, parts = price_routes(routes, surface, classes, layers, RES)
    assert total.loc["a", "km"] == pytest.approx(4)
    assert total.loc["a", "equiv_km"] == pytest.approx(10)
    split = parts.set_index("layers")
    assert split.loc[0, ["km", "equiv_km"]].tolist() == pytest.approx([2.5, 2.5])
    assert split.loc[1, ["km", "equiv_km"]].tolist() == pytest.approx([1.5, 7.5])
    assert expected_table(table, total).loc["a"].tolist() == pytest.approx([4, 10])


def test_snap_and_straight_line_floor_follow_the_router() -> None:
    surface, classes, layers, routes, _, table = _setup()
    total, _ = price_routes(routes, surface, classes, layers, RES)
    table["snap_km"], table["straight_km"] = 1.0, 6.0
    # 5 km cost 11; raised to 6 km at the same cost per km
    assert expected_table(table, total).loc["a"].tolist() == pytest.approx([6, 6 * 11 / 5])


def test_a_correct_run_passes_every_check() -> None:
    assert {k: v for k, v in _status(*_setup()).items() if k != "snap"} == dict.fromkeys(
        ["cost", "length", "passable", "steps", "target", "layers", "unrouted"], "ok"
    )


def test_planted_errors_are_found() -> None:
    surface, classes, layers, routes, seeds, table = _setup()
    wrong = table.assign(routed_cost_equiv_km=10.5, routed_length_km=4.2, routed_target_id=6)
    s = _status(surface, classes, layers, routes, seeds, wrong, [("park", 5, 4)])
    assert [s[k] for k in ("cost", "length", "target", "layers")] == ["crit"] * 4

    surface.friction[2, 2] = np.nan  # a barrier across the route
    assert _status(surface, classes, layers, routes, seeds, table)["passable"] == "crit"

    gap = routes.set_geometry([LineString([(500_500, 5_002_500), (504_500, 5_002_500)])], crs=CRS)
    assert _status(*_setup()[:3], gap, seeds, table)["steps"] == "crit"


def test_missing_route_line_is_not_taken_for_a_match() -> None:
    """A routed cell of 4 km whose line is absent from the routes file must fail."""
    surface, classes, layers, routes, seeds, table = _setup()
    table = pd.concat([table, table.rename(index={"a": "b"})]).rename_axis("cell")
    assert _status(surface, classes, layers, routes, seeds, table)["cost"] == "crit"


def test_encoded_line_decodes_to_the_same_points() -> None:
    line = gpd.GeoSeries([LineString([(10.0, 50.0), (10.1, 50.05), (10.2, 50.0)])], crs=4326)
    q = np.array(_encode(line.to_crs(CRS))[0]).reshape(-1, 2).cumsum(axis=0) / 1e5
    assert q == pytest.approx(np.array(line.iloc[0].coords), abs=1e-5)
