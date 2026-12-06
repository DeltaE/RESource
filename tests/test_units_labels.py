"""LCOE unit label must match the computation in score.py (USD/MWh)."""

from RESource.units import UNITS


def test_lcoe_unit_is_usd_per_mwh():
    assert UNITS["p_lcoe"] == "USD/MWh"
