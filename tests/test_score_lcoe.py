"""Hand-checkable tests for the LCOE scoring maths in ``RESource.score``.

Every number below can be verified on paper. ``CellScorer`` normally needs a full
regional config; the maths methods only use ``self.resource_type`` and each other, so
we bind them to a tiny stand-in object instead of loading a configuration.

Units (from the docstrings in score.py):
    capex, grid_connection_cost_per_km, tx_line_rebuild_cost -> M$ (per MW / per km)
    fom -> M$/MW/yr,  vom -> M$/MWh,  capacity -> MW,  LCOE result -> $/MWh
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from RESource.score import CellScorer


def _scorer(resource_type: str = "solar") -> SimpleNamespace:
    """A minimal object exposing the CellScorer maths without parsing a config."""
    s = SimpleNamespace(resource_type=resource_type)
    for name in (
        "get_CRF",
        "calculate_total_cost",
        "calculate_total_cost_smooth_scaling",
        "calculate_score",
        "calculate_score_debug",
    ):
        setattr(s, name, getattr(CellScorer, name).__get__(s))
    return s


def _row(**overrides) -> pd.Series:
    """Toy cell: 1 MW solar, CF 0.5, 1 M$/MW capex, grid at 0 km, no O&M."""
    values = {
        "potential_capacity_solar": 1.0,
        "CF": 0.5,
        "dist_km": 0.0,
        "grid_connection_cost_per_km_solar": 0.0,
        "tx_line_rebuild_cost_solar": 0.0,
        "capex_solar": 1.0,
        "fom_solar": 0.0,
        "vom_solar": 0.0,
    }
    values.update(overrides)
    return pd.Series(values)


# --- Capital recovery factor ---------------------------------------------------------


def test_crf_matches_textbook_value() -> None:
    """Toy: r=7 %, N=25 yr -> CRF = 0.07*1.07^25 / (1.07^25 - 1) ~= 0.0858."""
    assert _scorer().get_CRF(0.07, 25) == pytest.approx(0.085811, rel=1e-4)


def test_crf_single_year_is_one_plus_r() -> None:
    """Toy: repaying 1 M$ in one year at 10 % costs 1.10 M$ -> CRF = 1.1."""
    assert _scorer().get_CRF(0.10, 1) == pytest.approx(1.10)


def test_crf_non_positive_lifetime_returns_zero() -> None:
    """Current contract: N <= 0 yields 0 (no annuity), not an exception."""
    assert _scorer().get_CRF(0.07, 0) == 0


def test_crf_zero_discount_rate_limit_is_one_over_n() -> None:
    """Toy: r=0, N=20 -> straight-line repayment, CRF = 1/20 = 0.05."""
    assert _scorer().get_CRF(0.0, 20) == pytest.approx(0.05)


# --- Grid-connection cost variants ---------------------------------------------------


@pytest.mark.parametrize(
    ("capacity_mw", "factor"),
    [(50, 1.0), (51, 0.85), (200, 0.85), (201, 0.70), (500, 0.70), (501, 0.60)],
)
def test_tiered_grid_cost_boundaries(capacity_mw: float, factor: float) -> None:
    """Toy: 10 km x (1 + 0) M$/km = 10 M$ base grid cost, capex 0 -> 10 x tier factor.

    Tier edges are inclusive on the upper bound (50 MW is still 'small').
    """
    total = _scorer().calculate_total_cost(10, 1.0, 0.0, 0.0, capacity_mw)
    assert total == pytest.approx(10 * factor)


def test_smooth_scaling_below_reference_is_unscaled() -> None:
    """Toy: 20 MW (< 100 MW reference): 5 km x 2 M$/km + 1 M$ + 20 MW x 1 M$/MW = 31."""
    assert _scorer().calculate_total_cost_smooth_scaling(5, 2.0, 1.0, 1.0, 20) == 31.0


def test_smooth_scaling_above_reference_uses_power_law() -> None:
    """Toy: 400 MW, capex 0: grid 10 M$ x (400/100)^0.8 = 10 x 3.031 = 30.31 M$."""
    total = _scorer().calculate_total_cost_smooth_scaling(10, 1.0, 0.0, 0.0, 400)
    assert total == pytest.approx(10 * 4**0.8)


def test_tx_rebuild_cost_is_lump_sum_in_smooth_but_per_km_in_tiered() -> None:
    """Pins a units inconsistency for maintainer review (see tests/README.md).

    Toy: 10 km, 0 M$/km connection, 1 M$ rebuild, 10 MW, capex 0.
    - smooth (used by calculate_score): rebuild added once           -> 1 M$
    - tiered calculate_total_cost:       rebuild multiplied by 10 km -> 10 M$
    """
    s = _scorer()
    assert s.calculate_total_cost_smooth_scaling(10, 0.0, 1.0, 0.0, 10) == 1.0
    assert s.calculate_total_cost(10, 0.0, 1.0, 0.0, 10) == 10.0


# --- LCOE per cell -------------------------------------------------------------------


def test_lcoe_capex_only_toy() -> None:
    """Toy: 1 MW, CF 0.5 -> 4380 MWh/yr. 1 M$ x CRF 0.1 = 0.1 M$/yr.

    LCOE = 0.1e6 $ / 4380 MWh = 22.83 $/MWh.
    """
    lcoe = _scorer().calculate_score(_row(), "dist_km", "CF", CRF=0.1)
    assert lcoe == pytest.approx(0.1e6 / 4380)


def test_lcoe_adds_fom_and_vom() -> None:
    """Toy: add FOM 0.02 M$/MW/yr and VOM 1e-6 M$/MWh (= 1 $/MWh).

    LCOE = (0.1 + 0.02) e6 / 4380 + 1 = 27.40 + 1 = 28.40 $/MWh.
    """
    row = _row(fom_solar=0.02, vom_solar=1e-6)
    lcoe = _scorer().calculate_score(row, "dist_km", "CF", CRF=0.1)
    assert lcoe == pytest.approx(0.12e6 / 4380 + 1.0)


def test_lcoe_halves_when_capacity_factor_doubles() -> None:
    """With capex-only costs, LCOE is inversely proportional to CF."""
    s = _scorer()
    low = s.calculate_score(_row(CF=0.2), "dist_km", "CF", CRF=0.1)
    high = s.calculate_score(_row(CF=0.4), "dist_km", "CF", CRF=0.1)
    assert low == pytest.approx(2 * high)


def test_lcoe_zero_energy_returns_sentinel() -> None:
    """CF 0 (or capacity 0) returns the 999999 $/MWh sentinel, not inf/NaN."""
    assert _scorer().calculate_score(_row(CF=0.0), "dist_km", "CF", CRF=0.1) == 999999.0


def test_lcoe_uses_resource_specific_columns() -> None:
    """A wind scorer reads *_wind columns and ignores *_solar ones."""
    row = _row()
    for col in list(row.index):
        if col.endswith("_solar"):
            row[col.replace("_solar", "_wind")] = row[col]
    row["capex_solar"] = 999.0  # must not be used
    lcoe = _scorer("wind").calculate_score(row, "dist_km", "CF", CRF=0.1)
    assert lcoe == pytest.approx(0.1e6 / 4380)


def test_debug_breakdown_sums_to_total() -> None:
    """Debug components add up to the reported LCOE."""
    row = _row(fom_solar=0.02, vom_solar=1e-6, dist_km=3.0, grid_connection_cost_per_km_solar=0.5)
    out = _scorer().calculate_score_debug(row, "dist_km", "CF", CRF=0.1)
    parts = (
        out["capex_component_per_mwh"] + out["fom_component_per_mwh"] + out["vom_component_per_mwh"]
    )
    assert math.isclose(out["lcoe"], parts)


def test_debug_matches_score_only_below_reference_capacity() -> None:
    """Pins: debug omits the >100 MW grid scaling that calculate_score applies.

    Toy: 3 km x 0.5 M$/km grid. At 50 MW both agree; at 400 MW they differ.
    """
    s = _scorer()
    for capacity, should_match in ((50.0, True), (400.0, False)):
        row = _row(
            potential_capacity_solar=capacity,
            dist_km=3.0,
            grid_connection_cost_per_km_solar=0.5,
        )
        score = s.calculate_score(row, "dist_km", "CF", CRF=0.1)
        debug = s.calculate_score_debug(row, "dist_km", "CF", CRF=0.1)["lcoe"]
        assert math.isclose(score, debug) is should_match


def test_om_unit_labels_match_score_maths() -> None:
    """score.py multiplies FOM by MW (per year) and VOM by MWh, so the labels must say so."""
    from RESource.units import UNITS

    assert UNITS["fom"] == "Mil. USD/MW/yr"
    assert UNITS["vom"] == "Mil. USD/MWh"
