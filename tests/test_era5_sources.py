"""Tests for selecting the ERA5 source (Earth Data Hub or CDS) and its fallback."""

import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from RESource import era5_cutout
from RESource.era5_cutout import (
    EDH_API_KEY_ENV,
    load_edh_api_key,
    prepare_era5_cutout,
    prepare_with_fallback,
    resolve_era5_modules,
)


class FakeCutout:
    def __init__(self, module, outcome=None, prepared=False):
        self.path = Path("unused.nc")
        self.module = module
        self.outcome = outcome
        self.prepared = prepared
        self.prepared_features = pd.Series(dtype=object)
        self.available_features = pd.Series(["wnd100m"], index=[(str(module), "wind")])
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
    [
        ("era5-edh", ["era5-edh"]),
        ("era5", ["era5"]),
        (["era5"], ["era5"]),
        (["era5-edh", "era5"], ["era5-edh", "era5"]),
    ],
)
def test_resolve_modules_keeps_the_order(module, expected):
    assert resolve_era5_modules({"module": module}) == expected


@pytest.mark.parametrize("module", [None, "sarah", ["era5-edh", "sarah"], ["era5", "era5"], []])
def test_resolve_rejects_unsupported_or_repeated(module):
    with pytest.raises(ValueError, match="cutout.module"):
        resolve_era5_modules({"module": module})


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


class Opener:
    """Opens fake cutouts at one path and records which modules were asked for."""

    def __init__(self, path, outcomes):
        self.path, self.outcomes, self.opened = path, outcomes, []

    def __call__(self, module):
        self.opened.append(module)
        cutout = FakeCutout(module, self.outcomes.get(module))
        cutout.path = self.path
        cutout.data = SimpleNamespace(close=lambda: None)
        return cutout


BOTH = ["era5-edh", "era5"]


def test_fallback_is_not_used_when_the_first_source_works(tmp_path, key_file, cds_calls):
    opener = Opener(tmp_path / "PE_2024.nc", {})

    cutout = prepare_with_fallback(opener, BOTH, edh_credentials_path=key_file)

    assert cutout.module == "era5-edh" and opener.opened == ["era5-edh"] and cds_calls == []


def test_fallback_warns_and_keeps_the_partial_file(tmp_path, key_file, cds_calls, monkeypatch):
    warnings = []
    monkeypatch.setattr(era5_cutout.utils, "print_warning", warnings.append)
    path = tmp_path / "PE_2024.nc"
    path.write_text("partial")
    opener = Opener(path, {"era5-edh": RuntimeError("503 from EDH")})

    cutout = prepare_with_fallback(opener, BOTH, edh_credentials_path=key_file)

    assert cutout.module == "era5" and len(cds_calls) == 1
    assert "503 from EDH" in warnings[0] and "Falling back to 'era5'" in warnings[0]
    assert not path.exists()
    assert [p.read_text() for p in tmp_path.glob("PE_2024.era5-edh_partial_*.nc")] == ["partial"]


def test_missing_key_falls_back_only_when_a_second_source_is_listed(tmp_path, cds_calls):
    missing = tmp_path / "missing.yaml"
    opener = Opener(tmp_path / "PE_2024.nc", {})

    assert prepare_with_fallback(opener, BOTH, edh_credentials_path=missing).module == "era5"
    with pytest.raises(RuntimeError, match="credentials/README.md"):
        prepare_with_fallback(opener, ["era5-edh"], edh_credentials_path=missing)


def test_last_source_error_is_raised(tmp_path, key_file, monkeypatch):
    def fail(cutout, **kwargs):
        raise RuntimeError("CDS rejected the request")

    monkeypatch.setattr(era5_cutout, "prepare_cutout_with_retry", fail)
    opener = Opener(tmp_path / "PE_2024.nc", {"era5-edh": RuntimeError("down")})

    with pytest.raises(RuntimeError, match="CDS rejected"):
        prepare_with_fallback(opener, BOTH, edh_credentials_path=key_file)


@pytest.mark.parametrize("module", ["era5-edh", "era5"])
def test_prepare_creates_missing_cutout_folder(module, tmp_path, key_file, cds_calls):
    cutout = FakeCutout(module)
    cutout.path = tmp_path / "cutout" / "Country" / "R1_2024.nc"
    prepare_era5_cutout(cutout, edh_credentials_path=key_file)
    assert cutout.path.parent.is_dir()
