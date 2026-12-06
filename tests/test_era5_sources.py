"""Tests for selecting a single ERA5 source (Earth Data Hub or CDS) via config."""

import os
from pathlib import Path

import pytest

from RESource import era5_cutout
from RESource.era5_cutout import (
    EDH_API_KEY_ENV,
    load_edh_api_key,
    prepare_era5_cutout,
    resolve_era5_module,
)


class FakeCutout:
    def __init__(self, module, outcome=None, prepared=False):
        self.path = Path("unused.nc")
        self.module = module
        self.outcome = outcome
        self.prepared = prepared
        self.calls = 0
        self.env_key_seen = None

    def prepare(self, **kwargs):
        self.calls += 1
        self.env_key_seen = os.environ.get(EDH_API_KEY_ENV)
        if isinstance(self.outcome, Exception):
            raise self.outcome


@pytest.fixture(autouse=True)
def no_env_key(monkeypatch):
    monkeypatch.delenv(EDH_API_KEY_ENV, raising=False)


@pytest.fixture
def key_file(tmp_path):
    path = tmp_path / "edh_api.yaml"
    path.write_text("edh_pat_dummy\n", encoding="utf-8")
    return path


@pytest.fixture
def cds_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        era5_cutout, "prepare_cutout_with_retry", lambda c, **kw: calls.append((c, kw))
    )
    return calls


@pytest.mark.parametrize(
    ("module", "expected"),
    [("era5-edh", "era5-edh"), ("era5", "era5"), (["era5"], "era5"), (["era5-edh"], "era5-edh")],
)
def test_resolve_single_module(module, expected):
    assert resolve_era5_module({"module": module}) == expected


@pytest.mark.parametrize("module", [None, "sarah", ["era5-edh", "era5"], []])
def test_resolve_rejects_unsupported_or_multiple(module):
    with pytest.raises(ValueError, match="cutout.module"):
        resolve_era5_module({"module": module})


def test_key_loading_formats_and_precedence(tmp_path, key_file, monkeypatch):
    assert load_edh_api_key(key_file) == "edh_pat_dummy"

    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("api_key: from_mapping\n", encoding="utf-8")
    assert load_edh_api_key(mapping) == "from_mapping"

    assert load_edh_api_key(tmp_path / "missing.yaml") is None

    empty = tmp_path / "empty.yaml"
    empty.write_text("api_key: ''\n", encoding="utf-8")
    with pytest.raises(ValueError, match="api_key"):
        load_edh_api_key(empty)

    monkeypatch.setenv(EDH_API_KEY_ENV, "from_env")
    assert load_edh_api_key(key_file) == "from_env"


def test_edh_scopes_key_to_prepare_and_skips_cds(key_file, cds_calls):
    cutout = FakeCutout("era5-edh")

    prepare_era5_cutout(cutout, edh_credentials_path=key_file)

    assert cutout.calls == 1
    assert cutout.env_key_seen == "edh_pat_dummy"
    assert EDH_API_KEY_ENV not in os.environ
    assert cds_calls == []


def test_edh_error_is_not_retried_on_cds(key_file, cds_calls):
    cutout = FakeCutout("era5-edh", RuntimeError("401 Unauthorized"))

    with pytest.raises(RuntimeError, match="401"):
        prepare_era5_cutout(cutout, edh_credentials_path=key_file)

    assert cds_calls == []
    assert EDH_API_KEY_ENV not in os.environ


def test_edh_without_key_fails_with_instructions(tmp_path, cds_calls):
    cutout = FakeCutout("era5-edh")

    with pytest.raises(RuntimeError, match="credentials/README.md"):
        prepare_era5_cutout(cutout, edh_credentials_path=tmp_path / "missing.yaml")

    assert cutout.calls == 0 and cds_calls == []


def test_cds_module_uses_retry_wrapper(tmp_path, cds_calls):
    cutout = FakeCutout(["era5"])

    prepare_era5_cutout(
        cutout, edh_credentials_path=tmp_path / "missing.yaml", cds_retry={"max_attempts": 2}
    )

    assert cds_calls[0][0] is cutout
    assert cds_calls[0][1]["max_attempts"] == 2


def test_prepared_cutout_is_not_touched(key_file, cds_calls):
    cutout = FakeCutout("era5-edh", prepared=True)

    prepare_era5_cutout(cutout, edh_credentials_path=key_file)

    assert cutout.calls == 0 and cds_calls == []
