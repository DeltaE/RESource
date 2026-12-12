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
            "ids": ["a", "b"],
            "lon": [1, 2],
            "lat": [1, 2],
            "lcoe": [10, 20],
            "capacity": [1, 3],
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
            "ids": ["same", "same"],
            "src": [0, 1],
            "lon": [1, 2],
            "lat": [1, 2],
            "lcoe": [10, 20],
            "capacity": [1, 3],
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
                "x": [capacity],
                "y": [capacity],
                "lcoe_solar": [10 * capacity],
                "potential_capacity_solar": [capacity],
                "solar_CF_mean": [cf],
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
            "ids": cells["ids"],
            "src": cells["src"],
            "region": cells["region"],
            "lon": cols["x"],
            "lat": cols["y"],
            "lcoe": cols["lcoe_solar"],
            "capacity": cols["potential_capacity_solar"],
            "cf": cols["solar_CF_mean"],
        },
        "options": {"by": "both", "k": 1, "cost_weight": 0.3, "scope": scope},
    }
    clusters = json.loads(cluster_explorer.cluster_cells_json(json.dumps(payload)))
    assert clusters["info"]["n_clusters"] == expected_clusters
    assert [(cell["cell"], cell["source"], cell["region"]) for cell in clusters["cells"]] == [
        ("same", 0, "A"),
        ("same", 1, "B"),
    ]
    assert all(cell["cluster"] for cell in clusters["cells"])
    profiles = json.loads(cluster_explorer.cluster_profiles_summary(paths, "solar", payload))
    assert len(profiles["profile"]["ids"]) == expected_clusters
    assert profiles["profile"]["fleet"]["mean"] == pytest.approx(0.65)


def test_cost_bands_without_edges_give_one_band():
    """No LCOE edges means one band holding every eligible cell; no equal-capacity split."""
    cells = pd.DataFrame(
        {
            "lon": [0.0, 1.0, 2.0],
            "lat": [0.0, 0.0, 0.0],
            "lcoe": [10.0, 20.0, 30.0],
            "capacity": [300.0, 50.0, 300.0],
        },
        index=["a", "b", "c"],
    )
    res = cluster_explorer.cluster_cells(cells, by="bands", k=5, min_mw=100)
    assert res["cells"]["rank"].tolist() == [1, 1, 1]
    assert res["clusters"]["capacity_MW"].tolist() == [650.0]
    assert res["info"]["band_rule"] == "LCOE edges"


def test_cost_bands_keep_small_bands_and_flag_them():
    """A band below the minimum is kept and flagged below_min, never merged or dropped."""
    cells = pd.DataFrame(
        {
            "lon": [0.0, 1.0, 2.0],
            "lat": [0.0, 0.0, 0.0],
            "lcoe": [10.0, 20.0, 30.0],
            "capacity": [40.0, 150.0, 150.0],
        },
        index=["a", "b", "c"],
    )
    res = cluster_explorer.cluster_cells(cells, by="bands", edges=[12], min_mw=100)
    assert res["cells"]["rank"].tolist() == [1, 2, 2]
    assert res["info"]["n_excluded_below_min"] == 0
    assert [b["below_min"] for b in res["info"]["band_table"]] == [True, False]


def test_exports_record_settings_filters_and_store_runs(tmp_path):
    """Every cluster export carries the dash settings, the filters and each store's run record."""
    import io

    path = tmp_path / "store.h5"
    times = pd.date_range("2024-01-01", periods=24, freq="h").as_unit("ns")
    pd.DataFrame({"a": 0.2, "b": 0.6}, index=times).to_hdf(path, key="timeseries/solar")
    p = {
        "cells": {
            "ids": ["a", "b"],
            "lon": [1, 2],
            "lat": [1, 2],
            "lcoe": [10, 20],
            "capacity": [1, 3],
        },
        "options": {"by": "bands", "k": 3, "min_mw": 1, "max_lcoe": 1e6},
    }
    meta = json.loads(cluster_explorer.export_metadata_json(path, "solar", p))
    assert meta["settings"]["by"] == "bands" and meta["settings"]["min_mw"] == 1
    assert meta["filters"]["max_lcoe"] == 1e6 and "min_band_rule" in meta["filters"]
    assert meta["stores"][0]["file"]
    csv = json.loads(cluster_explorer.cluster_profiles_csv(path, "solar", p))["csv"]
    assert csv.startswith("# RESource dash cluster export") and "settings: by=bands" in csv
    assert not pd.read_csv(io.StringIO(csv), comment="#", index_col=0).empty


def test_cost_bands_from_user_edges_report_capacity_per_band():
    """User edges 85 and 95 split cells at 80/88/92/120 USD/MWh into [<85], [85, 95), [>=95]."""
    cells = pd.DataFrame(
        {
            "lon": [0.0, 1.0, 2.0, 3.0],
            "lat": [0.0] * 4,
            "lcoe": [80.0, 88.0, 92.0, 120.0],
            "capacity": [50.0, 200.0, 300.0, 40.0],
        },
        index=list("abcd"),
    )
    res = cluster_explorer.cluster_cells(cells, by="bands", edges=[95, 85], min_mw=100)
    assert res["cells"]["rank"].tolist() == [1, 2, 2, 3]
    table = res["info"]["band_table"]
    assert [b["capacity_MW"] for b in table] == [50.0, 500.0, 40.0]
    assert [b["below_min"] for b in table] == [True, False, True]
    assert (table[1]["from"], table[1]["to"]) == (85.0, 95.0)
    assert res["info"]["edges"] == [85.0, 95.0]


def test_cost_bands_with_no_edges_give_one_band():
    """An empty edge list is the user's choice of one band, not a fall-back to equal capacity."""
    cells = pd.DataFrame(
        {"lon": [0.0, 1.0], "lat": [0.0, 0.0], "lcoe": [80.0, 120.0], "capacity": [40.0, 30.0]},
        index=["a", "b"],
    )
    res = cluster_explorer.cluster_cells(cells, by="bands", edges=[], min_mw=100)
    assert res["cells"]["rank"].tolist() == [1, 1]
    assert res["info"]["band_table"][0]["below_min"] is True
