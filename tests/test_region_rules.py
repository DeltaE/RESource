"""Per-region rules: ``region_overrides`` and the ``regions`` key of custom land layers."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from RESource import cli
from RESource.AttributesParser import AttributesParser
from RESource.step_cache import StepCache
from RESource.timeseries import Timeseries
from RESource.utility import load_config, resolve_config, resolve_region_config

BASE = """
country: Testland
weather_year: 2024
Scenario: {run_id: T}
default_CRS: {degrees: EPSG:4326, meters: EPSG:3035}
region_mapping:
  R1: {name: One}
  R2: {name: Two}
weather:
  GWA: {era5_reference_years: [2000, 2024]}
custom_land_layers:
  rasters:
  - {name: everywhere}
  - {name: only_r2, regions: [R2]}
  vectors:
  - {name: parks}
region_overrides:
  R1:
    weather: {GWA: {era5_reference_years: null}}
    custom_land_layers:
      vectors: {$append: [{name: r1_rule}]}
"""


@pytest.fixture
def config_path(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "base.yaml"
    path.write_text(BASE, encoding="utf-8")
    return path


def _names(config: dict, kind: str) -> list[str]:
    return [layer["name"] for layer in config["custom_land_layers"][kind]]


def test_override_applies_to_its_region_only(config_path) -> None:
    config = load_config(config_path)
    r1, record = resolve_region_config(config, "R1")
    r2, _ = resolve_region_config(config, "R2")

    assert _names(r1, "vectors") == ["parks", "r1_rule"]
    assert _names(r2, "vectors") == ["parks"]
    assert r1["weather"]["GWA"]["era5_reference_years"] is None
    assert r2["weather"]["GWA"]["era5_reference_years"] == [2000, 2024]
    # a saved regional config must not append the same rule again when it is reloaded
    assert "region_overrides" not in r1 and "region_overrides" not in r2
    assert record["override_paths"] == [
        "weather.GWA.era5_reference_years",
        "custom_land_layers.vectors.$append",
    ]


def test_layer_regions_key_limits_the_layer(config_path) -> None:
    config = load_config(config_path)
    r1, record = resolve_region_config(config, "R1")
    r2, _ = resolve_region_config(config, "R2")
    assert _names(r1, "rasters") == ["everywhere"]
    assert _names(r2, "rasters") == ["everywhere", "only_r2"]
    assert record["layers_not_in_region"] == ["only_r2"]


def test_parser_cache_and_provenance_see_the_merged_config(config_path) -> None:
    r1 = AttributesParser(config_path, "r1", "wind")
    r2 = AttributesParser(config_path, "R2", "wind")
    assert _names(r1.config, "vectors") == ["parks", "r1_rule"]
    assert r1.config_provenance["region_rules"]["region"] == "R1"
    assert r1.config_provenance["region_rules"]["overrides"]["weather"] == {
        "GWA": {"era5_reference_years": None}
    }
    hashes = [StepCache(p.store, p.config, "wind")._compute_hash("cell_capacity") for p in (r1, r2)]
    assert hashes[0] != hashes[1]


def test_null_reference_years_turn_off_the_fixed_factor(config_path) -> None:
    parser = AttributesParser(config_path, "R1", "wind")
    assert Timeseries.get_era5_reference_mean(parser) is None


def test_scenario_appends_add_to_the_base_regional_list(config_path) -> None:
    """Base appends r1_rule and the scenario appends r1_extra: R1 gets both."""
    scenario = config_path.with_name("s.yaml")
    scenario.write_text(
        "extends: base.yaml\n"
        "region_overrides:\n"
        "  R1: {custom_land_layers: {vectors: {$append: [{name: r1_extra}]}}}\n",
        encoding="utf-8",
    )
    r1, _ = resolve_region_config(load_config(scenario), "R1")
    assert _names(r1, "vectors") == ["parks", "r1_rule", "r1_extra"]


UPDATE = "{$update: {parks: {role: flag, extra: {b: 2}}}, $append: [{name: new}]}"


def _with_parks(config_path) -> None:
    text = BASE.replace("- {name: parks}", "- {name: parks, buffer: 100, extra: {a: 1}}")
    config_path.write_text(text, encoding="utf-8")


def test_update_changes_one_inherited_layer(config_path) -> None:
    """In an extends file: other keys and other layers stay, $append works alongside."""
    _with_parks(config_path)
    scenario = config_path.with_name("s.yaml")
    scenario.write_text(
        f"extends: base.yaml\ncustom_land_layers: {{vectors: {UPDATE}}}\n", encoding="utf-8"
    )
    expected = {"name": "parks", "buffer": 100, "role": "flag", "extra": {"a": 1, "b": 2}}
    assert load_config(scenario)["custom_land_layers"]["vectors"] == [expected, {"name": "new"}]


def test_update_in_region_overrides(config_path) -> None:
    """A scenario updates an inherited layer and one the base appends for R1 only."""
    _with_parks(config_path)
    scenario = config_path.with_name("s.yaml")
    scenario.write_text(
        "extends: base.yaml\nregion_overrides: {R1: {custom_land_layers: {vectors: "
        "{$update: {parks: {role: flag}, r1_rule: {buffer: 5}}}}}}\n",
        encoding="utf-8",
    )
    config = load_config(scenario)
    parks = {"name": "parks", "buffer": 100, "extra": {"a": 1}}
    r1, _ = resolve_region_config(config, "R1")
    r2, _ = resolve_region_config(config, "R2")
    assert r1["custom_land_layers"]["vectors"] == [
        {**parks, "role": "flag"},
        {"name": "r1_rule", "buffer": 5},
    ]
    assert r2["custom_land_layers"]["vectors"] == [parks]


@pytest.mark.parametrize("wrap", ["{}", "region_overrides: {{R1: {{{}}}}}"])
def test_update_of_an_unknown_layer_is_an_error(config_path, wrap) -> None:
    config_path.write_text(
        "region_mapping: {R1: {}}\ncustom_land_layers: {vectors: [{name: parks}]}\n",
        encoding="utf-8",
    )
    scenario = config_path.with_name("s.yaml")
    rule = "custom_land_layers: {vectors: {$update: {prks: {role: flag}}}}"
    scenario.write_text("extends: base.yaml\n" + wrap.format(rule) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prks"):
        load_config(scenario)


def test_append_to_a_missing_list_gives_a_list(config_path) -> None:
    config_path.write_text(
        "region_mapping: {R1: {}}\n"
        "region_overrides: {R1: {infrastructure: {routing: {barriers: {$append: [a.gpkg]}}}}}\n",
        encoding="utf-8",
    )
    r1, _ = resolve_region_config(load_config(config_path), "R1")
    assert r1["infrastructure"]["routing"]["barriers"] == ["a.gpkg"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("region_overrides: {R9: {weather: {}}}", "R9"),
        ("region_overrides: {R1: {wether: {}}}", "wether"),
        ("region_overrides: {R1: {region_overrides: {}}}", "region_overrides"),
        ("custom_land_layers: {vectors: [{name: a, regions: [R9]}]}", "R9"),
        ("custom_land_layers: {vectors: [{name: a, regions: R1}]}", "must be a list"),
        ("region_overrides: {ON: {weather: {}}}", "quote"),  # YAML reads a bare ON as true
    ],
)
def test_wrong_rules_are_rejected_when_the_config_is_loaded(tmp_path, text, message) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("region_mapping: {R1: {}}\n" + text + "\n", encoding="utf-8")
    with pytest.raises((ValueError, TypeError), match=message):
        resolve_config(path)


def test_cli_rollup_gets_the_regional_config(config_path, monkeypatch, tmp_path) -> None:
    seen, builds = {}, []

    class Builder:
        def __init__(self, resource_type, **_kwargs):
            self.store, self.resource_type = tmp_path / "s.h5", resource_type

        def build(self, **options):
            builds.append((self.resource_type, options["route"]))

    monkeypatch.setattr(cli.RES, "RESources_builder", Builder)
    monkeypatch.setattr(
        cli,
        "build_region_aggregated_capacity",
        lambda store_path, config, region_short_code: seen.update({region_short_code: config}),
    )
    monkeypatch.setattr("sys.argv", ["resource", str(config_path), "-r", "R1", "R2"])
    assert cli.main() == 0
    assert _names(seen["R1"], "vectors") == ["parks", "r1_rule"]
    assert _names(seen["R2"], "vectors") == ["parks"]
    # routing covers both technologies, so it runs once per region, after the last one
    assert builds == [("wind", False), ("solar", None)] * 2


def test_vector_layer_without_features_in_the_region_excludes_nothing() -> None:
    """All 100 km2 stay available when the layer's only feature is 1000 km away."""
    from atlite.gis import shape_availability

    from RESource.lands import load_layers_to_excluder

    region = gpd.GeoDataFrame(geometry=[box(4e6, 3e6, 4.01e6, 3.01e6)], crs="EPSG:3035")
    far = gpd.GeoDataFrame(geometry=[box(5e6, 3e6, 5.01e6, 3.01e6)], crs="EPSG:3035")
    layer = {"name": "far", "gdf": far.to_crs(4326), "stepwise_plot_title": "far", "buffer": 500}
    excluder = load_layers_to_excluder(
        "EPSG:3035", "wind", None, region, [], [layer], plot_layer_impacts=False
    )
    available, _ = shape_availability(region.geometry, excluder)
    assert available.sum() * excluder.res**2 == pytest.approx(100e6)


def test_cli_names_the_region_with_wrong_routing_settings(config_path, monkeypatch) -> None:
    argv = ["resource", str(config_path), "--validate-only", "--route", "-r", "R1"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="R1: infrastructure.routing: missing"):
        cli.main()
