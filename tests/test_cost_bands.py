"""Cost bands on a capacity-weighted supply curve (``RESource.cost_bands``)."""

import pandas as pd
import pytest

from RESource.cost_bands import capacity_bands


def _bands(lcoe, cap, units=None, min_capacity=100.0, max_bands=5):
    index = [f"r{i}" for i in range(len(lcoe))]
    return capacity_bands(
        pd.Series(lcoe, index=index, dtype=float),
        pd.Series(cap, index=index, dtype=float),
        min_capacity=min_capacity,
        max_bands=max_bands,
        units=None if units is None else pd.Series(units, index=index, dtype=object),
    )


def test_equal_units_give_one_band_each_from_cheapest():
    bands = _bands([50, 10, 40, 20, 30], [100] * 5)
    assert bands.tolist() == [5, 1, 4, 2, 3]
    assert bands.dtype == "Int64" and bands.name == "band"


def test_band_count_is_capped_and_capacity_is_near_equal():
    # 10 units of 100 MW: k = min(5, 1000 // 100) = 5 bands of 200 MW each.
    bands = _bands(list(range(10)), [100] * 10)
    assert bands.value_counts().sort_index().tolist() == [2, 2, 2, 2, 2]
    # A total of 250 MW allows only two bands (k = 250 // 100 = 2, 125 MW each); the third
    # unit's midpoint sits exactly on the 125 MW boundary and opens band 2.
    assert _bands([1, 2, 3, 4, 5], [50] * 5).tolist() == [1, 1, 2, 2, 2]


def test_small_band_merges_into_closer_cost_neighbour_cheaper_on_tie():
    # 50 MW at 20 is equally close to 10 and 30 -> joins the cheaper band.
    assert _bands([10, 20, 30], [300, 50, 300]).tolist() == [1, 1, 2]
    # 50 MW at 28 is closer to the 30 band -> joins the dearer band.
    assert _bands([10, 28, 30], [300, 50, 300]).tolist() == [1, 2, 2]


def test_every_band_reaches_the_minimum_and_bands_rise_in_cost():
    lcoe = [90, 97, 104, 104, 108, 115, 120, 121, 129, 129]
    cap = [191, 225, 244, 74, 61, 11, 265, 130, 169, 301]
    bands = _bands(lcoe, cap, min_capacity=200)
    df = pd.DataFrame(
        {"band": bands, "cap": cap, "lc": [a * b for a, b in zip(lcoe, cap, strict=True)]}
    )
    per = df.groupby("band").sum()
    assert (per["cap"] >= 200).all()
    assert per["lc"].div(per["cap"]).is_monotonic_increasing
    assert per["cap"].sum() == sum(cap)  # bands only partition the capacity


def test_pieces_of_one_unit_share_a_band_and_are_combined():
    # Pieces a1, a2 of unit "a" (100 MW at 10 and 100 MW at 50 -> 200 MW at 30) stay together.
    bands = _bands([10, 50, 20, 40], [100, 100, 200, 200], units=["a", "a", "b", "c"])
    assert bands.iloc[0] == bands.iloc[1]
    assert bands.tolist() == [2, 2, 1, 3]


def test_total_below_minimum_has_no_viable_band():
    bands = _bands([60, 70], [40, 50])
    assert bands.isna().all()


def test_tuple_units_and_empty_input():
    bands = _bands([10, 11, 30], [150, 50, 200], units=[(1.0, 2.0), (1.0, 2.0), (1.25, 2.0)])
    assert bands.tolist() == [1, 1, 2]
    empty = capacity_bands(
        pd.Series([], dtype=float), pd.Series([], dtype=float), min_capacity=100, max_bands=5
    )
    assert empty.empty


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_capacity": 0, "max_bands": 5},
        {"min_capacity": 100, "max_bands": 0},
        {"min_capacity": 100, "max_bands": 2.5},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        capacity_bands(pd.Series([1.0]), pd.Series([1.0]), **kwargs)


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        _bands([float("nan"), 1], [100, 100])
    with pytest.raises(ValueError):
        _bands([1, 2], [100, -1])
    with pytest.raises(ValueError):
        capacity_bands(
            pd.Series([1.0], index=["a"]),
            pd.Series([1.0], index=["b"]),
            min_capacity=1,
            max_bands=1,
        )
