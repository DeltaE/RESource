"""Config-hash step cache (``RESource.step_cache``).

A step is skipped only if (1) the config keys it depends on are unchanged AND (2) its
output key is in the HDF5 store. A wrong "skip" reuses stale results, so these tests
check each way a step should be forced to rerun.
"""

from __future__ import annotations

import pandas as pd
import pytest

from RESource.step_cache import StepCache


@pytest.fixture
def config() -> dict:
    return {
        "grid_cell_resolution": {"dx": 0.25},
        "region_mapping": {"BC": {"name": "British Columbia"}},
        "admin_boundary": {},
        "default_CRS": 4326,
        "lands": {"GAEZ": {"x": 1}, "plot_layer_impacts": False},
        "technology": {},
        "filters": {},
        "custom_land_layers": {},
        "unrelated": "a",
    }


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "store.h5"
    pd.DataFrame({"x": [1]}).to_hdf(path, key="cells")
    return path


def test_fresh_step_is_not_current(store, config) -> None:
    assert not StepCache(store, config, "solar").is_current("grid_cells", "cells")


def test_done_step_is_current_and_persists_across_instances(store, config) -> None:
    StepCache(store, config, "solar").mark_done("grid_cells")
    assert StepCache(store, config, "solar").is_current("grid_cells", "cells")
    assert store.with_suffix(".checksums.json").is_file()


def test_relevant_config_change_forces_rerun(store, config) -> None:
    """Toy: resolution 0.25 -> 0.1 changes the grid, so grid_cells must rerun."""
    StepCache(store, config, "solar").mark_done("grid_cells")
    config["grid_cell_resolution"] = {"dx": 0.1}
    assert not StepCache(store, config, "solar").is_current("grid_cells", "cells")


def test_unrelated_config_change_keeps_cache(store, config) -> None:
    StepCache(store, config, "solar").mark_done("grid_cells")
    config["unrelated"] = "b"
    assert StepCache(store, config, "solar").is_current("grid_cells", "cells")


def test_plot_only_toggle_does_not_invalidate_capacity(store, config) -> None:
    """lands.plot_layer_impacts only draws diagnostics; results are unaffected."""
    StepCache(store, config, "solar").mark_done("cell_capacity")
    config["lands"]["plot_layer_impacts"] = True
    assert StepCache(store, config, "solar").is_current("cell_capacity")


def test_missing_output_key_forces_rerun(store, config) -> None:
    StepCache(store, config, "solar").mark_done("grid_cells")
    assert not StepCache(store, config, "solar").is_current("grid_cells", "absent_key")


def test_wind_and_solar_caches_are_independent(store, config) -> None:
    StepCache(store, config, "solar").mark_done("grid_cells")
    assert not StepCache(store, config, "wind").is_current("grid_cells", "cells")


def test_invalidate_and_unknown_step(store, config) -> None:
    cache = StepCache(store, config, "solar")
    cache.mark_done("grid_cells")
    cache.invalidate("grid_cells")
    assert not cache.is_current("grid_cells")
    assert not cache.is_current("no_such_step")


def test_corrupt_sidecar_means_rerun(store, config) -> None:
    store.with_suffix(".checksums.json").write_text("{not json")
    assert not StepCache(store, config, "solar").is_current("grid_cells")


def test_mixed_type_keys_hash_deterministically(store, config) -> None:
    """Config dicts with int and str keys (e.g. years) must not break json sorting."""
    config["region_mapping"] = {2024: "a", "BC": "b"}
    cache = StepCache(store, config, "solar")
    assert cache._compute_hash("grid_cells") == cache._compute_hash("grid_cells")


def test_default_crs_change_reruns_capacity(store, config) -> None:
    """Land availability is computed in the metric CRS, which may come from default_CRS."""
    StepCache(store, config, "solar").mark_done("cell_capacity")
    config["default_CRS"] = 3035
    assert not StepCache(store, config, "solar").is_current("cell_capacity")


def test_routing_settings_rerun_only_the_routing_step(store, config) -> None:
    config["infrastructure"] = {"transmission": {"proximity_filter_km": 100}}
    steps = ("grid_nodes", "scoring", "routing")
    cache = StepCache(store, config, "solar")
    for step in steps:
        cache.mark_done(step)
    config["infrastructure"]["routing"] = {"enabled": True, "resolution_m": 500}
    cache = StepCache(store, config, "solar")
    assert [cache.is_current(step) for step in steps] == [True, True, False]


def test_routing_reruns_when_friction_table_values_change(store, config, monkeypatch) -> None:
    """The config names the friction table; a change to its values in code must rerun routing."""
    from RESource import routing_step

    config["infrastructure"] = {"routing": {"enabled": True, "friction_table": "can_lc_bv"}}
    StepCache(store, config, "solar").mark_done("routing")
    changed = {**routing_step.FRICTION_TABLES["can_lc_bv"], 18: 99.0}
    monkeypatch.setitem(routing_step.FRICTION_TABLES, "can_lc_bv", changed)
    assert not StepCache(store, config, "solar").is_current("routing")
