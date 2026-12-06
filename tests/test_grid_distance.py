"""Distances from cells to the grid (``RESource.power_nodes``).

These distances multiply the grid-connection cost per km in the LCOE, so a scale
error goes straight into site rankings. They are geodesic (WGS84 ellipsoid) because
one degree of longitude shrinks with latitude: 111.3 km at the equator, 55.8 km at
60 deg N.
"""

from __future__ import annotations

import math

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from RESource.power_nodes import GridNodeLocator, geodesic_km


@pytest.mark.parametrize(
    ("lat", "expected_km"),
    [(0.0, 111.32), (23.7, 102.0), (49.0, 73.06), (60.0, 55.80)],
)
def test_one_degree_of_longitude_shrinks_with_latitude(lat, expected_km) -> None:
    """Toy: 1 deg east at the equator, Dhaka (23.7 N), the US-Canada border and 60 N."""
    assert geodesic_km(Point(0, lat), Point(1, lat)) == pytest.approx(expected_km, rel=2e-3)


def test_east_west_distance_no_longer_uses_equator_factor() -> None:
    """Regression at 55 N: the old flat factor overstated 1 deg east by 1/cos(55) = 1.74x."""
    km = geodesic_km(Point(-120, 55), Point(-119, 55))
    assert 111.32 / km == pytest.approx(1 / math.cos(math.radians(55)), rel=5e-3)


def test_nearest_station_distance_and_name() -> None:
    """Toy at 60 N: station B is 0.5 deg east (about 27.9 km); A is 1 deg north (111 km)."""
    buses = gpd.GeoDataFrame(
        {"name": ["A", "B"]}, geometry=[Point(10, 61), Point(10.5, 60)], crs="EPSG:4326"
    )
    from scipy.spatial import cKDTree

    tree = cKDTree([(p.x, p.y) for p in buses.geometry])
    name, km = GridNodeLocator.__find_nearest_station__(None, Point(10, 60), buses, tree)
    assert name == "B"
    assert km == pytest.approx(27.9, abs=0.1)


def test_connection_point_on_line_inside_cell() -> None:
    """Toy at 50 N: a line runs along the south edge of the cell, 0.1 deg below the centre.

    The nearest point is directly south; distance is 0.1 deg of latitude, about 11.1 km.
    """
    cell = box(0, 49.9, 0.2, 50.1)
    cells = gpd.GeoDataFrame(geometry=[cell], crs="EPSG:4326")
    lines = gpd.GeoDataFrame(geometry=[LineString([(0, 49.9), (0.2, 49.9)])], crs="EPSG:4326")
    point, km = GridNodeLocator.find_nearest_connection_point(
        None, Point(0.1, 50.0), cell, cells, lines
    )
    assert point.x == pytest.approx(0.1)
    assert point.y == pytest.approx(49.9)
    assert km == pytest.approx(11.12, abs=0.02)


def test_connection_point_falls_back_to_nearest_cell_with_lines() -> None:
    """A cell without lines connects via the closest cell that has one."""
    cells = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326")
    lines = gpd.GeoDataFrame(geometry=[LineString([(1.5, 0), (1.5, 1)])], crs="EPSG:4326")
    point, km = GridNodeLocator.find_nearest_connection_point(
        None, Point(0.5, 0.5), cells.geometry.iloc[0], cells, lines
    )
    assert point.x == pytest.approx(1.5)
    assert km == pytest.approx(111.32, rel=2e-3)
