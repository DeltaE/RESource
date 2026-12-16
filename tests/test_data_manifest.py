"""Tests for the automated per-run data manifest."""

import json

from RESource.data_manifest import write_data_manifest


def test_manifest_resolves_files_and_downstream(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data/cut").mkdir(parents=True)
    (repo / "data/cut/BC_2025.nc").write_bytes(b"x")
    (repo / "data/cut/BC_2024.nc").write_bytes(b"y")  # other year: not listed
    (repo / "data/gwa").mkdir()
    (repo / "data/gwa/BC_wspd.tif").write_bytes(b"z")  # region clip of configured name
    (repo / "credentials").mkdir()
    (repo / "credentials/key.yaml").write_text("secret")
    cfg = {
        "region_mapping": {"BC": {"timezone_convert": "Etc/GMT+8"}},
        "weather": {
            "cutout": {"root": "data/cut"},
            "GWA": {"root": "data/gwa", "rasters": {"ws": "wspd.tif"}, "url": "https://g.example"},
        },
        "infrastructure": {
            "CODERS": {"credentials_path": "credentials/key.yaml"},
            "transmission": {
                "cost_length_unit": "mile",
                "grid_connection_cost_per_Km": 2.6,
                "tx_line_rebuild_cost": 0.56,
                "cost_source": {"url": "https://miso.example"},
            },
        },
    }
    out = tmp_path / "run"
    out.mkdir()
    j, md = write_data_manifest(out, "RUN", cfg, "BC", 2025, repo_root=repo, hash_cache=None)
    m = json.loads(j.read_text())
    paths = [f["path"] for d in m["datasets"] for f in d["local_files"]]
    assert "data/cut/BC_2025.nc" in paths and "data/cut/BC_2024.nc" not in paths
    assert "data/gwa/BC_wspd.tif" in paths
    assert not any("credentials" in p for p in paths)
    g = m["downstream_model"]["costs"]["grid_connection"]
    assert g["km_per_mile"] == 1.609344
    assert abs(g["used_per_km"]["grid_connection_cost_per_km"] - 2.6 / 1.609344) < 1e-9
    assert m["downstream_model"]["time_basis"]["timezone"] == "Etc/GMT+8"
    text = md.read_text()
    assert "For downstream models" in text and "Limitations" in text
