"""Tests for annualised model-cost columns in the cluster export."""

import json

import numpy as np
import pandas as pd
import pytest

from RESource.model_costs import (
    MODEL_COST_COLUMNS,
    add_model_cost_columns,
    capital_recovery_factor,
    write_model_cost_metadata,
)
from RESource.score import smooth_scaling_grid_cost


def _clusters():
    return pd.DataFrame(
        {
            "capex": [1.5, 1.2],
            "fom": [0.04, 0.02],
            "Operational_life": [20, 25],
            "potential_capacity": [50.0, 250.0],
            "nearest_station_distance_km": [10.0, 0.0],
        }
    )


def test_crf_known_value():
    # 7 %, 25 years -> 0.0858 (score.get_CRF docstring)
    assert capital_recovery_factor(0.07, 25) == pytest.approx(0.08581, abs=1e-5)
    assert capital_recovery_factor(0.0, 20) == pytest.approx(0.05)


def test_columns_and_values():
    out = add_model_cost_columns(_clusters(), 0.07, 2.6, 0.56)
    assert set(MODEL_COST_COLUMNS) <= set(out.columns)
    # below reference capacity: no scaling
    g0 = (10 * 2.6 + 0.56) / 50
    assert out.loc[0, "grid_capex"] == pytest.approx(g0)
    # above reference: power-law scaling shared with the LCOE
    g1 = smooth_scaling_grid_cost(0.0, 2.6, 0.56, 250.0) / 250.0
    assert out.loc[1, "grid_capex"] == pytest.approx(g1)
    expected = (1.5 + g0) * capital_recovery_factor(0.07, 20) + 0.04
    assert out.loc[0, "capital_cost_annualised"] == pytest.approx(expected)
    assert np.all(out["capital_cost_annualised"] < out["capex_total"])


def test_input_not_mutated_and_missing_column():
    df = _clusters()
    add_model_cost_columns(df, 0.07, 2.6, 0.56)
    assert "grid_capex" not in df.columns
    with pytest.raises(KeyError):
        add_model_cost_columns(df.drop(columns="fom"), 0.07, 2.6, 0.56)


def test_metadata_does_not_invent_currency(tmp_path):
    cfg = {"economic_parameters": {"discount_rate": 0.07}}
    meta = json.loads(write_model_cost_metadata(tmp_path / "m.json", cfg, "wind").read_text())
    assert meta["discount_rate"] == 0.07
    assert meta["cost_currency"] is None and meta["cost_dollar_year"] is None
    assert "capital_cost_annualised" in meta["units"]


def test_metadata_records_sources_and_limits(tmp_path):
    cost_csv = tmp_path / "atb.csv"
    pd.DataFrame(
        {
            "atb_year": [2024],
            "core_metric_parameter": ["OCC"],
            "core_metric_variable": [2024],
            "scenario": ["Moderate"],
            "value": [1564.6],
        }
    ).to_csv(cost_csv, index=False)
    cfg = {
        "infrastructure": {
            "transmission": {
                "cost_source": {"url": "https://example.org/guide"},
                "grid_connection_cost_per_Km": 2.6,
            }
        },
        "technology": {"resource_specs": {"wind": {"cost_data": str(cost_csv)}}},
    }
    meta = json.loads(write_model_cost_metadata(tmp_path / "m.json", cfg, "wind").read_text())
    rec = meta["technology_cost_source"]["technology_cost_record"]
    assert rec[0]["core_metric_parameter"] == "OCC" and rec[0]["core_metric_variable"] == 2024
    assert meta["grid_cost_source"]["url"] == "https://example.org/guide"
    assert meta["limitations"]


def test_pack_readme(tmp_path):
    (tmp_path / "clusters").mkdir()
    (tmp_path / "clusters" / "a.csv").write_text("x")
    from RESource.model_costs import write_results_pack_readme

    text = write_results_pack_readme(
        tmp_path, "config/CAN/x.yaml", 2025, "BC", "RUN", {"git_commit": "abc"}
    ).read_text()
    assert "uv run resource config/CAN/x.yaml --year 2025 -r BC" in text
    assert "clusters/a.csv" in text and "abc" in text


def test_transmission_costs_mile_to_km():
    from RESource.model_costs import KM_PER_MILE, transmission_costs_per_km

    per_km, rebuild = transmission_costs_per_km(
        {
            "cost_length_unit": "mile",
            "grid_connection_cost_per_Km": 2.6,
            "tx_line_rebuild_cost": 0.56,
        }
    )
    assert per_km == pytest.approx(2.6 / KM_PER_MILE) and rebuild == pytest.approx(
        0.56 / KM_PER_MILE
    )
    assert transmission_costs_per_km({"grid_connection_cost_per_Km": 2.6})[0] == 2.6  # default km
    with pytest.raises(ValueError):
        transmission_costs_per_km({"cost_length_unit": "furlong"})


def test_drop_small_clusters():
    from RESource.model_costs import drop_small_clusters

    c = pd.DataFrame({"cluster_id": ["a", "b", "c"], "potential_capacity": [0.0, 0.12, 50.0]})
    ts = pd.DataFrame({"a": [0.1], "b": [0.2], "c": [0.3]})
    keep, ts2, dropped = drop_small_clusters(c, ts, 1)
    assert list(keep.cluster_id) == ["c"] and list(ts2.columns) == ["c"]
    assert [d["cluster_id"] for d in dropped] == ["a", "b"]
    keep0, _, _ = drop_small_clusters(c, ts, 0)  # default drops only empty clusters
    assert list(keep0.cluster_id) == ["b", "c"]


def test_drop_small_clusters_id_in_index():
    from RESource.model_costs import drop_small_clusters

    c = pd.DataFrame(
        {"potential_capacity": [0.0, 50.0]}, index=pd.Index(["a", "c"], name="cluster_id")
    )
    ts = pd.DataFrame({"a": [0.1], "c": [0.3]})
    keep, ts2, dropped = drop_small_clusters(c, ts, 1)
    assert list(keep.index) == ["c"] and list(ts2.columns) == ["c"]
    assert dropped == [{"cluster_id": "a", "potential_capacity": 0.0}]
