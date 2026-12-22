"""get_root finds a RESource checkout or a study repository that uses it."""

import pytest

from RESource.utility import get_root


@pytest.mark.parametrize("package", ["src/RESource", "models/RESource"])
def test_root_is_found_from_a_notebook_folder(tmp_path, monkeypatch, package):
    (tmp_path / package).mkdir(parents=True)
    (tmp_path / "pyproject.toml").touch()
    notebooks = tmp_path / "notebooks/studies_X"
    notebooks.mkdir(parents=True)
    monkeypatch.chdir(notebooks)
    assert get_root() == tmp_path.resolve()


def test_root_falls_back_to_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "models/RESource").mkdir(parents=True)  # no pyproject.toml
    work = tmp_path / "models/study"
    work.mkdir()
    monkeypatch.chdir(work)
    assert get_root() == work.resolve()
