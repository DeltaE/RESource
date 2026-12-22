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
    # The CLI checks that the OSM extract exists; an empty file keeps the test
    # independent of locally downloaded data.
    pbf = tmp_path / "extract.osm.pbf"
    pbf.touch()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"extends: {Path('config/BGD/base.yaml').resolve()}\n"
        f"infrastructure:\n  OSM:\n    pbf_path: {pbf}\n"
    )
    monkeypatch.setattr("sys.argv", ["resource", str(config), "--year", "2024", "-r", "BD-02"])


def test_main_returns_one_when_all_jobs_fail(failing_run):
    assert cli.main() == 1


def test_entrypoint_exits_non_zero_when_all_jobs_fail(failing_run):
    with pytest.raises(SystemExit) as info:
        cli.entrypoint()
    assert info.value.code == 1
