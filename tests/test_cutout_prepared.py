"""``cutout_is_prepared`` must not depend on pandas string dtypes (atlite compares them)."""

import pandas as pd

from RESource.era5_cutout import cutout_is_prepared


class FakeCutout:
    prepared = False  # what atlite 0.8 with pandas 3 reports, even for complete files

    def __init__(self, have, need):
        def series(items, dtype):
            index = pd.MultiIndex.from_tuples([("era5", f) for f, _ in items])
            return pd.Series([v for _, v in items], index=index, dtype=dtype)

        self.prepared_features = series(have, object)
        self.available_features = series(need, "str")


ALL = [("wind", "wnd100m"), ("height", "height")]


def test_complete_cutout_is_prepared_despite_dtype_and_order() -> None:
    assert cutout_is_prepared(FakeCutout(ALL[::-1], ALL))


def test_missing_feature_is_not_prepared() -> None:
    assert not cutout_is_prepared(FakeCutout(ALL[:1], ALL))
