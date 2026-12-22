"""Tests for deterministic YAML configuration inheritance."""

import json
import os
from pathlib import Path

import pytest

from RESource.AttributesParser import AttributesParser
from RESource.utility import load_config, resolve_config


def test_inherited_config_deep_merges_and_replaces_lists(tmp_path: Path) -> None:
    """Mappings merge recursively while lists are intentional replacements."""
    base = tmp_path / "base.yaml"
    base.write_text(
        "region_mapping:\n  BC:\n    timezone: PST\n    tags: [base]\n"
        "Scenario:\n  run_id: base\n  Description: baseline\n"
        "custom_land_layers:\n  vectors: [conservation]\n",
        encoding="utf-8",
    )
    scenario = tmp_path / "scenarios/policy.yaml"
    scenario.parent.mkdir()
    scenario.write_text(
        "extends: ../base.yaml\n"
        "region_mapping:\n  BC:\n    tags: [policy]\n"
        "Scenario:\n  run_id: policy\n"
        "custom_land_layers:\n  vectors:\n    $append: [agriculture]\n",
        encoding="utf-8",
    )

    resolved, provenance = resolve_config(scenario)

    assert resolved["region_mapping"]["BC"] == {
        "timezone": "PST",
        "tags": ["policy"],
    }
    assert resolved["Scenario"] == {
        "run_id": "policy",
        "Description": "baseline",
    }
    assert resolved["custom_land_layers"]["vectors"] == ["conservation", "agriculture"]
    assert provenance["override_paths"] == [
        "region_mapping.BC.tags",
        "Scenario.run_id",
        "custom_land_layers.vectors.$append",
    ]
    assert len(provenance["sources"]) == 2
    assert load_config(scenario) == resolved


def test_inheritance_rejects_unknown_top_level_keys(tmp_path: Path) -> None:
    """A scenario cannot silently introduce a new configuration section."""
    base = tmp_path / "base.yaml"
    base.write_text("Scenario:\n  run_id: base\n", encoding="utf-8")
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text("extends: base.yaml\nScenairo:\n  run_id: typo\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Scenairo"):
        load_config(scenario)


def test_inheritance_rejects_cycles(tmp_path: Path) -> None:
    """Configuration inheritance cycles report the involved files."""
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("extends: second.yaml\n", encoding="utf-8")
    second.write_text("extends: first.yaml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Circular configuration inheritance"):
        load_config(first)


def test_wb6_baseline_config_initializes_parser(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("RESource.utility.ensure_path", lambda _path: tmp_path)

    parser = AttributesParser(
        config_file_path="config/WB6/scenarios/baseline.yaml",
        region_short_code="MK",
        resource_type="wind",
        weather_year=2024,
    )

    assert parser.RUN_ID.startswith("VRElow_2024_")
    assert parser.get_custom_land_layers_config() == {}  # WB6 configures none


# --------------------------------------------------------------------------------------
# Resolved-configuration snapshots
# --------------------------------------------------------------------------------------
# Every scenario under config/<ISO3>/scenarios/ is resolved (extends + deep merge) and
# compared with a reviewed JSON snapshot in tests/fixtures/config_snapshots/.  This is
# the "public API" contract (scientific assumptions and data provenance): any change to a CRS, threshold, buffer,
# data source, etc. shows up as a readable key-level diff instead of an opaque hash.
#
# Intentional change?  Review the diff, then regenerate and commit the snapshots:
#     RESOURCE_UPDATE_CONFIG_SNAPSHOTS=1 uv run pytest tests/test_config_inheritance.py
SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "config_snapshots"
SCENARIOS = sorted(Path("config").glob("*/scenarios/*.yaml"))


def _snapshot_path(scenario: Path) -> Path:
    return SNAPSHOT_DIR / f"{scenario.parts[-3]}__{scenario.stem}.json"


def _flatten(value, prefix: str = "") -> dict:
    """Toy: ``{"a": {"b": 1}}`` -> ``{"a.b": 1}`` (lists stay leaves)."""
    if isinstance(value, dict) and value:
        out = {}
        for key, child in value.items():
            out.update(_flatten(child, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def test_flatten_toy() -> None:
    assert _flatten({"a": {"b": 1, "c": [1, 2]}, "d": {}}) == {"a.b": 1, "a.c": [1, 2], "d": {}}


def test_every_scenario_has_a_snapshot() -> None:
    """A new scenario file must be reviewed and snapshotted before it is used."""
    assert SCENARIOS, "no scenario configs discovered under config/*/scenarios/"
    if os.environ.get("RESOURCE_UPDATE_CONFIG_SNAPSHOTS"):
        pytest.skip("snapshot update run")
    missing = [str(s) for s in SCENARIOS if not _snapshot_path(s).is_file()]
    assert not missing, f"scenario(s) without a reviewed snapshot: {missing}"


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda p: f"{p.parts[-3]}/{p.stem}")
def test_scenario_matches_reviewed_snapshot(scenario: Path) -> None:
    """Resolved scenario equals its reviewed snapshot; failures list changed keys."""
    resolved = json.loads(json.dumps(load_config(scenario), sort_keys=True, default=str))
    snapshot = _snapshot_path(scenario)
    if os.environ.get("RESOURCE_UPDATE_CONFIG_SNAPSHOTS"):
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(resolved, indent=2, sort_keys=True) + "\n")
        return
    if not snapshot.is_file():
        pytest.fail(f"no snapshot for {scenario}; see header comment to create one")
    expected = json.loads(snapshot.read_text())
    got, want = _flatten(resolved), _flatten(expected)
    diff = [
        f"  {key}: {want.get(key, '<absent>')!r} -> {got.get(key, '<absent>')!r}"
        for key in sorted(set(got) | set(want))
        if got.get(key, "<absent>") != want.get(key, "<absent>")
    ]
    assert not diff, f"{scenario} drifted from {snapshot.name}:\n" + "\n".join(diff)
