"""Software and model provenance recorded in each run's HDF5 ``_meta`` group."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def software_provenance(repo_root: Path = _REPO_ROOT) -> dict[str, Any]:
    """Return RESource/atlite versions and the git commit with a dirty flag.

    Values are ``None`` when unavailable (e.g. installed wheel without git); they are
    never guessed.
    """
    commit = _git(["rev-parse", "HEAD"], repo_root)
    status = _git(["status", "--porcelain", "--untracked-files=no"], repo_root)
    return {
        "resource_version": _package_version("deltae-resource"),
        "atlite_version": _package_version("atlite"),
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }


def turbine_provenance(resource_spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the configured turbine block (``resource_specs.wind.turbines``), if any."""
    turbines = resource_spec.get("turbines")
    return dict(turbines) if turbines else None
