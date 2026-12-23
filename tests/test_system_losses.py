"""Gross-to-net losses (``technology.resource_specs.<tech>.system_losses``).

Toy: a cell with hourly capacity factors 1.0, 0.5 and 0.0 and losses of 20 % must come out
as 0.8, 0.4 and 0.0. Every hour is scaled, so the stored mean always equals the series mean.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from RESource.step_cache import StepCache
from RESource.timeseries import Timeseries, system_losses


class ToyTimeseries(Timeseries):
    """Skips config loading; the time zone is fixed so hours do not shift."""

    region_timezone = "UTC"


@pytest.mark.parametrize("spec", [{}, {"system_losses": 0}, {"system_losses": None}])
def test_no_losses_by_default(spec) -> None:
    assert system_losses(spec, "wind") == 0.0


def test_losses_are_read_as_a_fraction() -> None:
    assert system_losses({"system_losses": 0.178}, "wind") == 0.178


@pytest.mark.parametrize("bad", [17.8, 1, -0.1, "0.178", True, float("nan")])
def test_bad_values_are_rejected(bad) -> None:
    """17.8 is a percentage by mistake; it must not turn into a negative output."""
    with pytest.raises(ValueError, match="system_losses"):
        system_losses({"system_losses": bad}, "wind")


@pytest.mark.parametrize(("spec", "expected"), [({}, [1.0, 0.5, 0.0]), ({"system_losses": 0.2}, [0.8, 0.4, 0.0])])  # fmt: skip
@pytest.mark.parametrize("tech", ["wind", "solar"])
def test_series_and_mean_are_net_of_losses(tech, spec, expected) -> None:
    time = pd.date_range("2024-01-01", periods=3, freq="h")
    gross = xr.DataArray(
        [[1.0], [0.5], [0.0]],
        dims=("time", "cell"),
        coords={"time": time, "cell": ["a"]},
        name=tech,
    )
    stored = {}
    ts = object.__new__(ToyTimeseries)
    ts.resource_type, ts.weather_year, ts.region_name = tech, 2024, "Toy"
    ts.resource_disaggregation_config = spec
    ts.datahandler = SimpleNamespace(to_store=lambda data, key, **_: stored.update({key: data}))
    ts.__process_WIND_timeseries__ = lambda *a, **k: gross
    ts.__process_PV_timeseries__ = lambda *a, **k: gross

    cells, series = ts.get_timeseries(
        pd.DataFrame({"x": [0.0]}, index=pd.Index(["a"], name="cell"))
    )

    assert series["a"].tolist() == pytest.approx(expected)
    assert cells.loc["a", f"{tech}_CF_mean"] == pytest.approx(sum(expected) / 3)
    assert stored[f"timeseries/{tech}"]["a"].tolist() == pytest.approx(expected)


def test_only_a_real_loss_makes_the_cache_stale(tmp_path) -> None:
    """Zero equals an absent key, so existing stores stay valid; 0.178 must rerun the CF step."""
    base = {"technology": {"resource_specs": {"wind": {"landuse_intensity": 3}}}}

    def cf_hash(value) -> str:
        config = copy.deepcopy(base)
        if value != "absent":
            config["technology"]["resource_specs"]["wind"]["system_losses"] = value
        before = copy.deepcopy(config)
        result = StepCache(tmp_path / "s.h5", config, "wind")._compute_hash("cf_timeseries")
        assert config == before
        return result

    assert cf_hash("absent") == cf_hash(0) == cf_hash(None)
    assert cf_hash(0.178) != cf_hash("absent")
