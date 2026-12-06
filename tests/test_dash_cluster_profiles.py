"""Profiles derived from the Cluster tab's exploratory grouping."""

import json

import numpy as np
import pandas as pd
import pytest

from RESource.dash import cluster_explorer, store_summary


def test_profiles_follow_cluster_settings_and_capacity(tmp_path):
    path = tmp_path / "store.h5"
    times = pd.date_range("2024-01-01", periods=48, freq="h")
    pd.DataFrame({"a": 0.2, "b": 0.6}, index=times).to_hdf(path, key="timeseries/solar")
    payload = {
        "cells": {
            "ids": ["a", "b"], "lon": [1, 2], "lat": [1, 2],
            "lcoe": [10, 20], "capacity": [1, 3],
        },
        "options": {"by": "cost", "k": 1, "scope": "store"},
    }

    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert result["info"]["n_clusters"] == 1
    assert result["profile"]["ids"] == ["C1"]
    assert result["profile"]["fleet"]["mean"] == pytest.approx(0.5)
    assert result["profile"]["site"]["C1"]["diurnal"] == pytest.approx([0.5] * 24)

    payload["options"].update(k=2, max_lcoe=10)
    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert result["info"]["n_clustered"] == 1
    assert result["info"]["n_excluded_over_limit"] == 1
    assert result["profile"]["fleet"]["mean"] == pytest.approx(0.2)


def test_profiles_combine_stores_and_reject_mismatched_hours(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    times = pd.date_range("2024-01-01", periods=24, freq="h")
    pd.DataFrame({"same": 0.2}, index=times).to_hdf(a, key="timeseries/wind")
    pd.DataFrame({"same": 0.8}, index=times).to_hdf(b, key="timeseries/wind")
    payload = {
        "cells": {
            "ids": ["same", "same"], "src": [0, 1], "lon": [1, 2], "lat": [1, 2],
            "lcoe": [10, 20], "capacity": [1, 3],
        },
        "options": {"by": "cost", "k": 1},
    }
    result = json.loads(cluster_explorer.cluster_profiles_summary([a, b], "wind", payload))
    assert result["profile"]["fleet"]["mean"] == pytest.approx(0.65)

    pd.DataFrame({"same": 0.8}, index=times + pd.Timedelta(hours=1)).to_hdf(
        b, key="timeseries/wind"
    )
    result = json.loads(cluster_explorer.cluster_profiles_summary([a, b], "wind", payload))
    assert "different hours" in result["error"]


def test_profile_stats_excludes_missing_values_from_hourly_weights():
    times = pd.date_range("2024-01-01", periods=3, freq="h")
    values = pd.DataFrame({"a": [0.2, np.nan, np.nan], "b": [0.6, 0.6, np.nan]}, index=times)
    stats = store_summary.profile_stats(values, [1, 3])
    assert stats["hourly"] == [0.5, 0.6, None]
