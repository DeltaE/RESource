"""Cell identifiers and spatial K-means labels used by ``RESource.cluster``.

Cell IDs are the primary key that joins cells, scores, time series and clusters
across pipeline steps, so their format and uniqueness are part of the data contract.
"""

from __future__ import annotations

import pandas as pd
import pytest

from RESource.cluster import _assign_cluster_no_spatial, assign_cluster_id


def _cells(**cols) -> pd.DataFrame:
    base = {"Region": ["British Columbia", "Alberta"], "x": [-123.5, -114.0], "y": [49.25, 51.0]}
    base.update(cols)
    return pd.DataFrame(base)


def test_cell_id_format_is_region_x_y() -> None:
    """Toy: ('British Columbia', -123.5, 49.25) -> 'BritishColumbia_-123.5_49.25'."""
    out = assign_cluster_id(_cells(), source_column="Region")
    assert list(out.index) == ["BritishColumbia_-123.5_49.25", "Alberta_-114.0_51.0"]
    assert out.index.name == "cell"
    assert out.index.is_unique


def test_cell_id_mutates_region_names_in_input() -> None:
    """Pinned side effect: the caller's frame loses spaces in region names."""
    cells = _cells()
    assign_cluster_id(cells, source_column="Region")
    assert "BritishColumbia" in cells["Region"].tolist()


def test_cell_id_collides_when_names_differ_only_by_spaces() -> None:
    """Toy: 'New Brunswick' and 'NewBrunswick' at the same x, y give one ID.

    Region names should therefore come from one boundary dataset (AGENTS.md).
    """
    cells = pd.DataFrame(
        {"Region": ["New Brunswick", "NewBrunswick"], "x": [1.0, 1.0], "y": [2, 2]}
    )
    assert not assign_cluster_id(cells, source_column="Region").index.is_unique


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "not defined"),
        ({"source_column": "Province"}, "does not exist"),
    ],
)
def test_cell_id_rejects_bad_source_column(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        assign_cluster_id(_cells(), **kwargs)


def test_cell_id_requires_coordinates() -> None:
    with pytest.raises(ValueError, match="'x' and 'y'"):
        assign_cluster_id(_cells().drop(columns="y"), source_column="Region")


def test_spatial_kmeans_groups_neighbours() -> None:
    """Toy: two tight groups of 3 points, far apart, k=2 -> two clean clusters."""
    group = pd.DataFrame({"x": [0, 0.1, 0.2, 10, 10.1, 10.2], "y": [0, 0.1, 0, 10, 10, 10.1]})
    out = _assign_cluster_no_spatial(group, optimal_k=2)
    labels = out["Cluster_No"].tolist()
    assert set(labels) == {1, 2}  # 1-based labels
    assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    assert "Cluster_No" not in group  # input untouched


def test_spatial_kmeans_is_deterministic_and_caps_k() -> None:
    """Fixed random_state gives repeatable labels; k is capped at the row count."""
    group = pd.DataFrame({"x": [0.0, 5.0], "y": [0.0, 5.0]})
    first = _assign_cluster_no_spatial(group, optimal_k=10)
    second = _assign_cluster_no_spatial(group, optimal_k=10)
    assert first["Cluster_No"].tolist() == second["Cluster_No"].tolist()
    assert first["Cluster_No"].nunique() == 2
