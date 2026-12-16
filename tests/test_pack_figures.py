"""Smoke test: pack figures are written from a minimal pack without a store."""

import numpy as np
import pandas as pd

from RESource.pack_figures import write_pack_figures


def test_pack_figures_without_store(tmp_path):
    cd = tmp_path / "clusters"
    cd.mkdir()
    idx = pd.date_range("2025-01-01", periods=48, freq="h")
    for t in ("wind", "solar"):
        c = pd.DataFrame(
            {
                "lcoe": [60.0, 80.0],
                "potential_capacity": [100.0, 200.0],
                "capex": [1.5, 1.5],
                "fom": [0.04, 0.04],
                "grid_capex": [0.1, 0.3],
                "crf": [0.09, 0.09],
                "capital_cost_annualised": [0.2, 0.25],
            },
            index=pd.Index([f"{t}_a", f"{t}_b"], name="cluster_id"),
        )
        c.to_csv(cd / f"resource_options_{t}_Region_2025.csv")
        pd.DataFrame(np.full((48, 2), 0.3), index=idx, columns=c.index).to_csv(
            cd / f"resource_options_{t}_Region_2025_timeseries.csv"
        )
    paths = write_pack_figures(tmp_path, "Region", 2025)
    assert {p.name for p in paths} == {"supply_curve.png", "cost_components.png", "cf_profiles.png"}
    assert all(p.stat().st_size > 0 for p in paths)
