"""Clean-up of run directories created eagerly by ``AttributesParser``.

``AttributesParser.__post_init__`` creates ``results/<Country>/<region>/<RUN_ID>/``
(and the ``vis`` folder) for every subclass, including tools that never write
results there (e.g. ``resource-cutout-multiyear``). Those tools call
:func:`remove_new_empty_dirs` afterwards.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def remove_new_empty_dirs(paths: Iterable[Path], existed_before: set[Path]) -> list[Path]:
    """Remove each path (and its empty sub-folders) if it is new and holds no files.

    Directories that existed before the tool ran, or that contain any file, are left
    untouched. Returns the directories removed.
    """
    removed: list[Path] = []
    for path in paths:
        path = Path(path).resolve()
        if path in existed_before or not path.is_dir():
            continue
        if any(p.is_file() for p in path.rglob("*")):
            continue
        for sub in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            sub.rmdir()
            removed.append(sub)
        path.rmdir()
        removed.append(path)
    return removed


def existing_dirs(root: Path, pattern: str) -> set[Path]:
    """Snapshot of directories under ``root`` matching ``pattern`` (resolved)."""
    return {p.resolve() for p in Path(root).glob(pattern) if p.is_dir()}
