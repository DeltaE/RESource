"""Choice of the number of clusters K (``cluster.find_optimal_K``) and timezone
conversion of hourly profiles (``Timeseries.__fix_timezone__``)."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from RESource.cluster import find_optimal_K
from RESource.timeseries import Timeseries

# --- optimal K -----------------------------------------------------------------------


def _lcoe(values) -> pd.DataFrame:
    return pd.DataFrame({"lcoe": values})


def test_three_obvious_groups_give_k3() -> None:
    """Toy LCOE values in three tight groups: 40, 80, 120 $/MWh (+/- 0.1).

    WCSS for k = 1..6 is [9600.06, 2400.06, 0.06, 0.04, 0.03, 0.01]; the total is
    12000.3. The tolerance 0.01 x total = 120 is first met at k = 3.
    """
    data = _lcoe([39.9, 40.0, 40.1, 79.9, 80.0, 80.1, 119.9, 120.0, 120.1])
    assert find_optimal_K("solar", data, "R", wcss_tolerance=0.01, max_k=6) == 3


def test_single_cell_region_has_one_cluster() -> None:
    assert find_optimal_K("wind", _lcoe([55.0]), "R", wcss_tolerance=0.05, max_k=5) == 1


def test_k_never_exceeds_number_of_cells() -> None:
    k = find_optimal_K("solar", _lcoe([10.0, 50.0, 90.0]), "R", wcss_tolerance=0.0, max_k=10)
    assert k == 3


def test_threshold_depends_on_max_k_and_may_be_unmet() -> None:
    """Pinned method choice (see tests/README.md).

    The threshold is tolerance x (sum of WCSS over k = 1..max_k), so it depends on
    max_k, and the function returns None when no tried k meets it.
    Toy: groups at 0, 10, 13, 30 with tolerance 0.05.
      max_k = 2: WCSS [933.52, 185.35], threshold 55.94 -> none met -> None
      max_k = 8: WCSS(3) = 9.02 <= threshold 56.40           -> K = 3
    """
    data = _lcoe([0, 0.1, 10, 10.1, 13, 13.1, 30, 30.1])
    assert find_optimal_K("solar", data, "R", wcss_tolerance=0.05, max_k=2) is None
    assert find_optimal_K("solar", data, "R", wcss_tolerance=0.05, max_k=8) == 3


# --- timezone ------------------------------------------------------------------------


def test_utc_profile_is_shifted_to_regional_time() -> None:
    """Toy: ERA5 hours are UTC. 2024-01-01 08:00 UTC is 00:00 in Vancouver (UTC-8)."""
    self = SimpleNamespace(region_name="BC", region_timezone="America/Vancouver")
    utc = pd.DataFrame(
        {"cf": [0.1, 0.2]}, index=pd.date_range("2024-01-01 08:00", periods=2, freq="h")
    )
    out = Timeseries.__fix_timezone__(self, utc)
    assert out.index[0] == pd.Timestamp("2024-01-01 00:00", tz="America/Vancouver")
    assert out["cf"].tolist() == [0.1, 0.2]


def test_already_localised_index_is_rejected() -> None:
    """A tz-aware index cannot be re-labelled as UTC; this guards double conversion."""
    self = SimpleNamespace(region_name="BC", region_timezone="America/Vancouver")
    aware = pd.DataFrame(
        {"cf": [0.1]}, index=pd.date_range("2024-01-01", periods=1, freq="h", tz="UTC")
    )
    with pytest.raises(TypeError):
        Timeseries.__fix_timezone__(self, aware)
