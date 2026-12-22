"""Missing local inputs are named before a run, and a failed GADM download says what to do."""

from pathlib import Path

import pytest
import yaml

import RESource.cli as cli
from RESource import boundaries, lands


def _config(tmp_path: Path, rasters=(), vectors=(), osm=None) -> dict:
    return {
        "country": "Testland",
        "region_mapping": {"T1": {"name": "Test"}},
        "infrastructure": {"OSM": osm or {}},
        "custom_land_layers": {"rasters": list(rasters), "vectors": list(vectors)},
    }


def test_missing_layers_lists_only_files_the_run_cannot_build(tmp_path: Path):
    root = str(tmp_path)
    (tmp_path / "present.tif").touch()
    (tmp_path / "built_classes.tif").touch()
    rasters = [
        {"name": "absent", "root": root, "raster": "absent.tif"},
        {"name": "present", "root": root, "raster": "present.tif"},
        {"name": "download", "root": root, "raster": "a.tif", "source": "https://example.org/a"},
        {"name": "tiles", "root": root, "raster": "b.tif", "tiles": ["https://example.org/b"]},
        {"name": "flag", "root": root, "raster": "c.tif", "role": "flag"},
        {"name": "other", "root": root, "raster": "d.tif", "resources": ["hydro"]},
        {"name": "cached", "root": root, "raster": "built.tif", "reclass": [[0, 1, 1]]},
    ]
    vectors = [
        # `source` alone is provenance for vectors; only `archive_glob` makes it a download.
        {"name": "v_absent", "root": root, "parquet": "v.parquet", "source": "https://example.org"},
        {
            "name": "v_zip",
            "root": root,
            "parquet": "w.parquet",
            "source": "https://example.org/w.zip",
            "archive_glob": "*.shp",
        },
        {"name": "v_sources", "root": root, "geojson": "x.geojson", "sources": {"zip": "u"}},
        {"name": "v_provider", "root": root, "provider": "government_conservation"},
    ]
    missing = lands.missing_local_layers(_config(tmp_path, rasters, vectors))
    assert missing == [
        ("absent", tmp_path / "absent.tif"),
        ("v_absent", tmp_path / "v.parquet"),
    ]


@pytest.mark.parametrize("layers", [None, {}, {"rasters": None, "vectors": None}])
def test_missing_layers_accepts_configs_without_layers(layers):
    assert lands.missing_local_layers({"custom_land_layers": layers}) == []


def _validate(monkeypatch, tmp_path: Path, config: dict) -> int:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        cli,
        "_build_run_log_paths",
        lambda **_kw: (tmp_path / "detail.log", tmp_path / "runtime.txt"),
    )
    monkeypatch.setattr(cli, "LATEST_DETAIL_LOG", tmp_path / "latest_detail")
    monkeypatch.setattr(cli, "LATEST_RUNTIME_LOG", tmp_path / "latest_runtime")
    monkeypatch.setattr("sys.argv", ["resource", str(path), "--validate-only"])
    try:
        return cli.main()
    except SystemExit as exc:
        return exc.code


def test_validate_only_names_every_missing_file(monkeypatch, tmp_path: Path, capsys):
    config = _config(
        tmp_path,
        rasters=[{"name": "cover", "root": str(tmp_path), "raster": "cover.tif"}],
        vectors=[{"name": "parks", "root": str(tmp_path), "geojson": "parks.geojson"}],
        osm={"source": "pbf", "pbf_path": str(tmp_path / "x.osm.pbf")},
    )
    assert _validate(monkeypatch, tmp_path, config) == 1
    captured = capsys.readouterr()
    for name in ("cover.tif", "parks.geojson", "x.osm.pbf"):
        assert name in captured.err
    assert "Configuration valid" not in captured.out


def test_validate_only_names_a_file_shared_by_regions_once(monkeypatch, tmp_path: Path, capsys):
    config = _config(
        tmp_path, rasters=[{"name": "cover", "root": str(tmp_path), "raster": "cover.tif"}]
    )
    config["region_mapping"]["T2"] = {"name": "Second"}
    assert _validate(monkeypatch, tmp_path, config) == 1
    assert capsys.readouterr().err.count("cover.tif") == 1


def test_validate_only_passes_when_files_exist(monkeypatch, tmp_path: Path, capsys):
    (tmp_path / "cover.tif").touch()
    config = _config(
        tmp_path, rasters=[{"name": "cover", "root": str(tmp_path), "raster": "cover.tif"}]
    )
    assert _validate(monkeypatch, tmp_path, config) == 0
    assert "Configuration valid" in capsys.readouterr().out


def _boundaries(monkeypatch, tmp_path: Path, error: Exception) -> boundaries.GADMBoundaries:
    def fail(**_kwargs):
        raise error

    monkeypatch.setattr(boundaries.pygadm, "AdmItems", fail)
    gadm = object.__new__(boundaries.GADMBoundaries)
    gadm.country, gadm.admin_level, gadm.gadm_root = "Testland", 1, tmp_path
    gadm.crs_d = "EPSG:4326"
    return gadm


def test_failed_gadm_download_names_the_local_file(monkeypatch, tmp_path: Path):
    # pygadm wraps every download failure in a plain Exception.
    gadm = _boundaries(monkeypatch, tmp_path, Exception("We cannot retrieve the data"))
    with pytest.raises(RuntimeError, match="gadm41_Testland_L1.geojson"):
        gadm.get_country_boundary()


def test_unknown_gadm_name_keeps_its_own_error(monkeypatch, tmp_path: Path):
    gadm = _boundaries(monkeypatch, tmp_path, ValueError("not part of GADM"))
    with pytest.raises(ValueError, match="not part of GADM"):
        gadm.get_country_boundary()
