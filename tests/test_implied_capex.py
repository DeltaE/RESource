"""implied_capex_from_tariff inverts the screening LCOE."""

import numpy as np
import pytest

from RESource.model_costs import capital_recovery_factor, implied_capex_from_tariff


def lcoe(capex, cf, g, fom, rate, years):
    crf = capital_recovery_factor(rate, years)
    return ((capex + g) * crf + fom) / (8760 * cf) * 1e6


def test_round_trip_weighted_mean():
    cf = np.array([0.17, 0.19, 0.0])
    g = np.array([0.05, 0.2, 0.1])
    w = np.array([2.0, 1.0, 5.0])  # zero-CF cell ignored
    capex = implied_capex_from_tariff(80.0, cf, g, 0.02, 0.08, 20, weights=w)
    got = np.average(lcoe(capex, cf[:2], g[:2], 0.02, 0.08, 20), weights=w[:2])
    assert got == pytest.approx(80.0)


def test_no_valid_cells():
    with pytest.raises(ValueError):
        implied_capex_from_tariff(80.0, [0.0], [0.1], 0.02, 0.08, 20)
