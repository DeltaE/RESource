"""Quality tab checks (``RESource.dash.quality``) on a toy store."""

from __future__ import annotations

import numpy as np
import pandas as pd

from RESource.dash.quality import quality_report, robust_z


def _store(tmp_path):
    n = 40
    rng = np.random.default_rng(0)
    cf = rng.uniform(0.2, 0.4, n)
    cells = pd.DataFrame(
        {
            "wind_CF_mean": cf,
            "lcoe_wind": 100 - 150 * cf,
            "potential_capacity_wind": np.full(n, 10.0),
            "Developable_area_wind": np.full(n, 2.0),
            "windspeed_ERA5": 5 + 10 * cf,
            "windspeed_gwa": 6 + 10 * cf,
            "geometry": [
                f"POLYGON (({i} 0, {i + 1} 0, {i + 1} 1, {i} 1, {i} 0))" for i in range(n)
            ],
        },
        index=pd.Index([f"c{i}" for i in range(n)], name="cell"),
    )
    cells.loc["c0", "wind_CF_mean"] = 1.3  # impossible
    cells.loc["c1", "potential_capacity_wind"] = 0.0  # excluded cell with a plant below
    plants = pd.DataFrame(
        {"technology": ["wind"], "latitude": [0.5], "longitude": [1.5], "name": ["F"]}
    )
    p = tmp_path / "s.h5"
    with pd.HDFStore(p, "w") as h:
        h.put("cells", cells)
        h.put("existing_plants", plants)
    return p


def test_quality_flags_impossible_values_and_plants(tmp_path) -> None:
    r = quality_report(_store(tmp_path), "wind")
    ids = {c["id"]: c for c in r["checks"]}
    assert ids["bounds:wind_CF_mean"]["status"] == "fail"
    assert ids["bounds:wind_CF_mean"]["rows"][0][0] == "c0"
    assert ids["plants:excluded"]["status"] == "warn"
    assert ids["plants:excluded"]["rows"] == [["F", "c1"]]
    assert ids["rel:wind_CF_mean:lcoe_wind"]["status"] == "ok"
    assert r["checks"][0]["status"] == "fail"  # sorted worst first


def test_robust_z_handles_constant_input() -> None:
    assert not robust_z(np.ones(5)).any()


def test_access_checks(tmp_path):
    p = _store(tmp_path)
    acc = pd.DataFrame(
        {
            "road_straight_km": np.linspace(0.5, 60, 40),
            "road_routed_km": np.linspace(0.6, 70, 40),
            "road_cost_equiv_km": [np.nan] + [1.0] * 39,
        },
        index=pd.Index([f"c{i}" for i in range(40)], name="cell"),
    )
    with pd.HDFStore(p, "a") as h:
        h.put("access/cells", acc, format="fixed")
    rep = quality_report(str(p), "wind")
    ids = {c["id"]: c for c in rep["checks"]}
    assert ids["access:unreachable"]["status"] == "warn"
    assert "access:far" in ids and ids["access:far"]["rows"]
    assert {"road_straight_km", "road_routed_km"} <= {d["col"] for d in rep["distributions"]}
