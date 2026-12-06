"""ATB cost year is config-driven with defaults that keep old behaviour."""

import pytest

from RESource.atb import resolve_cost_year


def test_default_used_when_key_absent():
    assert resolve_cost_year({}, 2022) == 2022


def test_config_value_overrides_default():
    assert resolve_cost_year({"cost_year": 2024}, 2022) == 2024


@pytest.mark.parametrize("bad", ["2024", 2024.0, True])
def test_non_integer_rejected(bad):
    with pytest.raises(ValueError):
        resolve_cost_year({"cost_year": bad}, 2022)
