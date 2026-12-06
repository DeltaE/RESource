"""Tools that do not write results must not leave empty run folders (register #2)."""

from pathlib import Path

from RESource.run_dirs import existing_dirs, remove_new_empty_dirs


def test_new_empty_dir_is_removed(tmp_path: Path):
    before = existing_dirs(tmp_path, "*/*")
    new = tmp_path / "BD-02" / "baseline_2001_20261205"
    (new / "wind").mkdir(parents=True)
    assert remove_new_empty_dirs([new], before)
    assert not new.exists()


def test_preexisting_or_nonempty_dirs_are_kept(tmp_path: Path):
    old = tmp_path / "BD-01" / "baseline_2024_20261205"
    old.mkdir(parents=True)
    before = existing_dirs(tmp_path, "*/*")
    full = tmp_path / "BD-03" / "baseline_2024_20261205"
    full.mkdir(parents=True)
    (full / "store.h5").write_bytes(b"x")
    assert remove_new_empty_dirs([old, full], before) == []
    assert old.exists() and full.exists()
