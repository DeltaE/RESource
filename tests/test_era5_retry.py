"""Tests for default transient CDS queue-limit handling."""

import inspect
import threading
import time
from types import SimpleNamespace

import atlite.data
import dask
import pytest
import xarray as xr

from RESource.era5_cutout import (
    DEFAULT_CDS_BASE_DELAY_SECONDS,
    DEFAULT_CDS_MAX_ATTEMPTS,
    DEFAULT_CDS_MAX_DELAY_SECONDS,
    prepare_cutout_with_retry,
)


class FakeCutout:
    """Minimal cutout that returns configured outcomes from prepare()."""

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = 0

    def prepare(self, **kwargs):
        self.calls += 1
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome


def test_prepare_serializes_atlite_features_and_restores_scheduler(monkeypatch, tmp_path):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def get_data(cutout, feature, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.1)
        with lock:
            active -= 1
        return xr.Dataset({feature: 1})

    module = SimpleNamespace(
        get_data=get_data,
        features={"first": ["first"], "second": ["second"]},
    )
    monkeypatch.setitem(atlite.data.datamodules, "test-era5", module)

    class Cutout:
        data = SimpleNamespace(attrs={})

        def prepare(self, **kwargs):
            assert kwargs["monthly_requests"] is True
            assert kwargs["concurrent_requests"] is False
            atlite.data.get_features(
                self,
                "test-era5",
                ["first", "second"],
                data_format="grib",
                tmpdir=tmp_path,
                monthly_requests=kwargs["monthly_requests"],
                concurrent_requests=kwargs["concurrent_requests"],
            )

    with dask.config.set(scheduler="threads", num_workers=2):
        prepare_cutout_with_retry(Cutout())
        assert dask.config.get("scheduler") == "threads"

    assert max_active == 1


def test_prepare_retries_temporary_cds_queue_limit():
    cutout = FakeCutout(
        [
            RuntimeError(
                "The job has been rejected: Number queued requests for this dataset "
                "is temporarily limited."
            ),
            None,
        ]
    )
    delays = []

    prepare_cutout_with_retry(
        cutout,
        max_attempts=3,
        base_delay_seconds=2,
        max_delay_seconds=10,
        sleep=delays.append,
    )

    assert cutout.calls == 2
    assert delays == [2]


def test_prepare_retries_new_cds_api_queue_limit_wording():
    """New CDS API (cds.climate.copernicus.eu/api) uses different wording than the old CDS API."""
    cutout = FakeCutout(
        [
            RuntimeError(
                "Maximum number queued requests for this dataset has been reached. "
                "Please configure your scripts to request data sequentially"
            ),
            None,
        ]
    )
    delays = []

    prepare_cutout_with_retry(
        cutout,
        max_attempts=3,
        base_delay_seconds=2,
        max_delay_seconds=10,
        sleep=delays.append,
    )

    assert cutout.calls == 2
    assert delays == [2]


def test_prepare_does_not_retry_invalid_cds_request():
    cutout = FakeCutout([RuntimeError("400 Bad Request: invalid variable")])

    with dask.config.set(scheduler="threads"):
        with pytest.raises(RuntimeError, match="invalid variable"):
            prepare_cutout_with_retry(cutout, sleep=lambda _: None)
        assert dask.config.get("scheduler") == "threads"

    assert cutout.calls == 1


def test_retry_policy_is_a_package_default():
    """Every scenario inherits the same retry policy without YAML configuration."""
    parameters = inspect.signature(prepare_cutout_with_retry).parameters

    assert parameters["max_attempts"].default == DEFAULT_CDS_MAX_ATTEMPTS == 6
    assert parameters["base_delay_seconds"].default == DEFAULT_CDS_BASE_DELAY_SECONDS == 60.0
    assert parameters["max_delay_seconds"].default == DEFAULT_CDS_MAX_DELAY_SECONDS == 900.0
