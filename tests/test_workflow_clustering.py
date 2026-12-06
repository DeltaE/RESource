"""Tests for optional pipeline clustering."""

from unittest.mock import MagicMock

import pytest

import RESource.RESources as resources
from RESource import cli, multiyear


@pytest.fixture
def builder(monkeypatch, tmp_path):
    """Create an isolated builder without regional inputs or downloads."""
    cache = MagicMock()
    cache.is_current.return_value = False
    monkeypatch.setattr(resources, "StepCache", lambda **kwargs: cache)
    monkeypatch.setattr(resources, "land_analytics_version", lambda *args: "test")
    monkeypatch.setattr(resources, "run_land_analytics", MagicMock())

    builder = MagicMock()
    builder.resource_type = "wind"
    builder.region_short_code = "BD-08"
    builder.region_name = "Sylhet"
    builder.weather_year = 2024
    builder.config = {}
    builder.store = tmp_path / "store.h5"
    builder.results_save_to = tmp_path
    builder.get_resource_disaggregation_config.return_value = {"max_capacity": 3}
    builder.get_clusters.return_value.clusters = "clusters"
    builder.get_cluster_timeseries.return_value = "profiles"
    builder.get_top_sites.return_value = ("selected", "selected profiles")
    return builder


def test_default_build_stops_after_cell_outputs(builder):
    resources.RESources_builder.build(builder)

    builder.get_CF_timeseries.assert_called_once()
    builder.score_cells.assert_called_once()
    builder.units.create_units_dictionary.assert_called_once()
    builder.get_clusters.assert_not_called()
    builder.get_cluster_timeseries.assert_not_called()
    builder.get_top_sites.assert_not_called()
    builder.export_results.assert_not_called()
    builder.dump_export_metadata.assert_not_called()


@pytest.mark.parametrize(
    ("options", "selection_expected"),
    [
        ({"make_clusters": True}, False),
        ({"select_top_sites": True}, True),
        ({"make_clusters": True, "select_top_sites": True}, True),
    ],
)
def test_requested_clustering_exports_results(builder, options, selection_expected):
    resources.RESources_builder.build(builder, **options)

    builder.get_clusters.assert_called_once()
    builder.get_cluster_timeseries.assert_called_once()
    assert builder.get_top_sites.called is selection_expected
    builder.export_results.assert_called_once()
    builder.dump_export_metadata.assert_called_once()


@pytest.mark.parametrize("cluster", [False, True])
def test_cli_passes_clustering_choice(monkeypatch, tmp_path, cluster):
    fake_builder = MagicMock()
    fake_builder.store = tmp_path / "store.h5"
    monkeypatch.setattr(cli.RES, "RESources_builder", MagicMock(return_value=fake_builder))
    monkeypatch.setattr(
        cli.utils,
        "resolve_config",
        lambda _: ({"country": "Test", "region_mapping": {"BD-08": {}}}, {}),
    )
    monkeypatch.setattr(cli.utils, "configure_runtime_logging", lambda path, **kwargs: path)
    monkeypatch.setattr(cli, "_write_latest_log_pointer", lambda *args: None)
    monkeypatch.setattr(cli, "build_region_aggregated_capacity", MagicMock())
    monkeypatch.setattr(cli, "write_runtime_log", MagicMock())
    monkeypatch.setattr(
        cli,
        "_build_run_log_paths",
        lambda **kwargs: (tmp_path / "detail.log", tmp_path / "runtime.log"),
    )
    arguments = ["resource", "config.yaml", "-r", "BD-08"]
    if cluster:
        arguments.append("--cluster")
    monkeypatch.setattr("sys.argv", arguments)

    assert cli.main() == 0
    assert fake_builder.build.call_count == 2
    for call in fake_builder.build.call_args_list:
        assert call.kwargs["make_clusters"] is cluster
        assert call.kwargs["select_top_sites"] is cluster


@pytest.mark.parametrize("cluster", [False, True])
def test_multiyear_forwards_clustering_option(monkeypatch, cluster):
    run = MagicMock()
    run.return_value.returncode = 0
    monkeypatch.setattr(multiyear.subprocess, "run", run)

    assert multiyear.run_year("config.yaml", 2024, ["BD-08"], cluster=cluster)
    cmd = run.call_args.args[0]
    assert ("--cluster" in cmd) is cluster
    assert cmd[-2:] == (["BD-08", "--cluster"] if cluster else ["--regions", "BD-08"])
