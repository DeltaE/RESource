"""Profiles derived from the Cluster tab's exploratory grouping."""

import json

import numpy as np
import pandas as pd
import pytest

from RESource.dash import cluster_explorer, store_summary


def test_profiles_follow_cluster_settings_and_capacity(tmp_path):
    path = tmp_path / "store.h5"
    times = pd.date_range("2024-01-01", periods=48, freq="h").as_unit("ns")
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

    payload["options"]["k"] = 2
    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert result["profile"]["ids"] == ["C1", "C2"]
    assert result["profile"]["site"]["C1"]["monthly"][0] == pytest.approx(0.2)
    assert result["profile"]["site"]["C2"]["monthly"][0] == pytest.approx(0.6)

    payload["options"].update(k=2, max_lcoe=10)
    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert result["info"]["n_clustered"] == 1
    assert result["info"]["n_excluded_over_limit"] == 1
    assert result["profile"]["fleet"]["mean"] == pytest.approx(0.2)
    payload["options"]["max_lcoe"] = 1
    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert "No cell has capacity" in result["error"]


def test_profiles_combine_stores_and_reject_mismatched_hours(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    times = pd.date_range("2024-01-01", periods=24, freq="h").as_unit("ns")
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


def test_profiles_report_missing_values(tmp_path):
    path = tmp_path / "store.h5"
    times = pd.date_range("2024-01-01", periods=24, freq="h").as_unit("ns")
    pd.DataFrame({"a": np.nan}, index=times).to_hdf(path, key="timeseries/solar")
    payload = {
        "cells": {"ids": ["a"], "lon": [1], "lat": [1], "lcoe": [10], "capacity": [1]},
        "options": {"k": 1},
    }
    result = json.loads(cluster_explorer.cluster_profiles_summary(path, "solar", payload))
    assert "No valid hourly profile values" in result["error"]


@pytest.mark.parametrize("scope, expected_clusters", [("store", 1), ("region", 2)])
def test_combined_summaries_cluster_and_profile_both_regions(tmp_path, scope, expected_clusters):
    times = pd.date_range("2024-01-01", periods=24, freq="h").as_unit("ns")
    paths = []
    summaries = []
    for region, capacity, cf in (("A", 1.0, 0.2), ("B", 3.0, 0.8)):
        path = tmp_path / f"resources_Test_{region}_run_2024_20261205.h5"
        pd.DataFrame(
            {
                "x": [capacity], "y": [capacity], "lcoe_solar": [10 * capacity],
                "potential_capacity_solar": [capacity], "solar_CF_mean": [cf],
            },
            index=["same"],
        ).to_hdf(path, key="cells")
        pd.DataFrame({"same": cf}, index=times).to_hdf(path, key="timeseries/solar")
        paths.append(path)
        summaries.append(json.loads(store_summary.summarize_store(str(path))))

    combined = json.loads(store_summary.combine_summaries(summaries, "All"))
    cells = combined["cells"]
    cols = cells["cols"]
    payload = {
        "cells": {
            "ids": cells["ids"], "src": cells["src"], "region": cells["region"],
            "lon": cols["x"], "lat": cols["y"], "lcoe": cols["lcoe_solar"],
            "capacity": cols["potential_capacity_solar"], "cf": cols["solar_CF_mean"],
        },
        "options": {"by": "both", "k": 1, "cost_weight": 0.3, "scope": scope},
    }
    clusters = json.loads(cluster_explorer.cluster_cells_json(json.dumps(payload)))
    assert clusters["info"]["n_clusters"] == expected_clusters
    assert [(cell["cell"], cell["source"], cell["region"]) for cell in clusters["cells"]] == [
        ("same", 0, "A"), ("same", 1, "B")
    ]
    assert all(cell["cluster"] for cell in clusters["cells"])
    profiles = json.loads(cluster_explorer.cluster_profiles_summary(paths, "solar", payload))
    assert len(profiles["profile"]["ids"]) == expected_clusters
    assert profiles["profile"]["fleet"]["mean"] == pytest.approx(0.65)
