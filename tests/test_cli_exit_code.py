"""`resource` must exit non-zero when any job fails (issue register #3)."""

from pathlib import Path

import pytest

import RESource.cli as cli


@pytest.fixture()
def failing_run(monkeypatch, tmp_path: Path):
    class _Failing:
        def __init__(self, **_kwargs):
            raise RuntimeError("simulated job failure")

    monkeypatch.setattr(cli.RES, "RESources_builder", _Failing)
    monkeypatch.setattr(
        cli,
        "_build_run_log_paths",
        lambda **_kw: (tmp_path / "detail.log", tmp_path / "runtime.txt"),
    )
    monkeypatch.setattr(cli, "LATEST_DETAIL_LOG", tmp_path / "latest_detail")
    monkeypatch.setattr(cli, "LATEST_RUNTIME_LOG", tmp_path / "latest_runtime")
    monkeypatch.setattr(
        "sys.argv", ["resource", "config/WB6/scenarios/baseline.yaml", "--year", "2024", "-r", "MK"]
    )


def test_main_returns_one_when_all_jobs_fail(failing_run):
    assert cli.main() == 1


def test_entrypoint_exits_non_zero_when_all_jobs_fail(failing_run):
    with pytest.raises(SystemExit) as info:
        cli.entrypoint()
    assert info.value.code == 1
