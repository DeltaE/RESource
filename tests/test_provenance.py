"""Run provenance: versions, git state and turbine model (issue register #5)."""

from pathlib import Path

from RESource.hdf5_handler import DataHandler
from RESource.provenance import software_provenance, turbine_provenance


def test_software_provenance_has_versions_and_git_state():
    info = software_provenance()
    assert set(info) == {"resource_version", "atlite_version", "git_commit", "git_dirty"}
    assert info["resource_version"]
    assert info["atlite_version"]
    assert info["git_commit"] is None or len(info["git_commit"]) == 40


def test_software_provenance_outside_git_is_none(tmp_path: Path):
    info = software_provenance(repo_root=tmp_path)
    assert info["git_commit"] is None and info["git_dirty"] is None


def test_turbine_provenance_round_trips_through_store_meta(tmp_path: Path):
    spec = {
        "turbines": {"NREL_ATB_type": "T3", "atlite": {1: {"name": "Enercon_E82_3000kW", "P": 3}}}
    }
    store = DataHandler(tmp_path / "s.h5")
    store.set_metadata(
        {"software": software_provenance(), "turbine_wind": turbine_provenance(spec)}
    )
    meta = store.get_metadata()
    assert meta["turbine_wind"]["atlite"]["1"]["name"] == "Enercon_E82_3000kW"
    assert meta["software"]["atlite_version"]
    assert turbine_provenance({}) is None
