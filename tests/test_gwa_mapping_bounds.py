"""Preselecting wind-atlas pixels by bounding box must not change the cell means."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from RESource.gwa import in_bounds


def cell_means(points, cells):
    joined = points.overlay(cells, how="intersection", keep_geom_type=False)
    return joined.select_dtypes("number").groupby(joined["cell"]).mean()


def test_preselection_gives_identical_means_including_edge_points():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 10, 4000), rng.uniform(0, 10, 4000)
    x[:50], y[50:100] = 3.0, 4.0  # pixels exactly on a cell edge
    points = gpd.GeoDataFrame(
        {"CF": rng.random(4000)}, geometry=gpd.points_from_xy(x, y), crs="EPSG:4326"
    )
    cells = gpd.GeoDataFrame(
        {"cell": ["a", "b"]}, geometry=[box(3, 4, 4, 5), box(4, 4, 5, 5)], crs="EPSG:4326"
    )

    near = points[in_bounds(x, y, cells.total_bounds)]

    assert 0 < len(near) < len(points)
    pd.testing.assert_frame_equal(
        cell_means(near, cells), cell_means(points, cells), check_exact=True
    )
