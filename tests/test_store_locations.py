from pathlib import Path

from RESource.AttributesParser import AttributesParser
from RESource.store_viewer import find_stores


def test_pipeline_store_is_shared_by_technologies_in_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "country": "Test Country",
        "Scenario": {"run_id": "baseline"},
        "region_mapping": {"AA": {}},
    }
    monkeypatch.setattr("RESource.AttributesParser.utils.resolve_config", lambda _: (config, {}))
    legacy = tmp_path / "data/store/TestCountry/AA/old.h5"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"existing")

    wind = AttributesParser("config.yaml", "aa", "wind", 2025)
    solar = AttributesParser("config.yaml", "AA", "solar", 2025)
    assert wind.store == solar.store
    assert wind.store.parent == wind.results_save_to
    assert wind.store.name == f"resources_TestCountry_AA_{wind.RUN_ID}.h5"
    assert not wind.store.exists()
    assert legacy.read_bytes() == b"existing"


def test_find_stores_searches_results_and_legacy_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    new = Path("results/Test/AA/run/new.h5")
    legacy = Path("data/store/Test/AA/old.h5")
    for path in (new, legacy):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert set(find_stores()) == {new, legacy}
    assert find_stores("data/store") == [legacy]


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_find_stores_works_from_a_notebook_folder(tmp_path, monkeypatch):
    store = _touch(tmp_path / "repo/results/Test/AA/run/new.h5")
    _touch(tmp_path / "repo/pyproject.toml")
    # a notebook folder may hold its own results/ with CSV exports only
    _touch(tmp_path / "repo/notebooks/study/results/table.csv")
    monkeypatch.chdir(tmp_path / "repo/notebooks/study")
    assert find_stores() == [store]


def test_find_stores_stops_at_the_project_root(tmp_path, monkeypatch):
    _touch(tmp_path / "results/unrelated.h5")
    _touch(tmp_path / "repo/pyproject.toml")
    monkeypatch.chdir(tmp_path / "repo")
    assert find_stores() == []


def test_find_stores_reaches_the_study_repository_from_the_submodule(tmp_path, monkeypatch):
    store = _touch(tmp_path / "study/results/Test/AA/run/new.h5")
    _touch(tmp_path / "study/models/RESource/pyproject.toml")
    _touch(tmp_path / "study/models/RESource/notebooks/explore_store.ipynb")
    monkeypatch.chdir(tmp_path / "study/models/RESource/notebooks")
    assert find_stores() == [store]
