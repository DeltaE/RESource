"""Wind CF_low/CF_high filter on stored capacities (issue register #1)."""

import pandas as pd
import pytest

from RESource.cf_filter import apply_cf_range_filter, cf_filter_settings


def _cells() -> pd.DataFrame:
    return pd.DataFrame(
        {"wind_CF_mean": [0.10, 0.15, 0.30, None], "potential_capacity_wind": [5.0, 6.0, 7.0, 8.0]}
    )


def test_cells_below_cf_low_get_zero_capacity_and_raw_is_kept():
    out = apply_cf_range_filter(_cells(), "wind", 0.15, 1.0, "wind_CF_mean")
    assert out["potential_capacity_wind"].tolist() == [0.0, 6.0, 7.0, 0.0]
    assert out["potential_capacity_wind_unfiltered"].tolist() == [5.0, 6.0, 7.0, 8.0]
    assert out["CF_in_range_wind"].tolist() == [False, True, True, False]


def test_filter_is_idempotent():
    once = apply_cf_range_filter(_cells(), "wind", 0.15, 1.0, "wind_CF_mean")
    twice = apply_cf_range_filter(once, "wind", 0.2, 1.0, "wind_CF_mean")
    assert twice["potential_capacity_wind"].tolist() == [0.0, 0.0, 7.0, 0.0]
    assert twice["potential_capacity_wind_unfiltered"].tolist() == [5.0, 6.0, 7.0, 8.0]


def test_settings_opt_in_only():
    assert cf_filter_settings({"CF_low": 0.2, "CF_high": 1}, "wind") is None
    assert cf_filter_settings({"CF_low": 0.15, "CF_high": 1, "apply_CF_filter": True}, "wind") == (
        0.15,
        1.0,
        "wind_CF_mean",
    )


@pytest.mark.parametrize(
    "spec", [{"apply_CF_filter": True}, {"apply_CF_filter": True, "CF_low": 0.5, "CF_high": 0.2}]
)
def test_settings_reject_bad_range(spec):
    with pytest.raises(ValueError):
        cf_filter_settings(spec, "wind")


def test_missing_column_raises():
    with pytest.raises(KeyError):
        apply_cf_range_filter(_cells(), "wind", 0.15, 1.0, "CF_IEC3")
