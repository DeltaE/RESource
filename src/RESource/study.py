"""Create isolated, browser-discoverable notebook study outputs.

``results/`` holds only what the RESource workflow produces. Everything a study notebook
or study script derives from those results (figures, tables, captions) is written next to
the notebook, under ``notebooks/<study>/outputs/``, which git ignores.
"""

from datetime import datetime
from pathlib import Path
from string import Template


def study_outputs_dir(root: Path, study: str) -> Path:
    """Folder for generated outputs of one study: ``<root>/notebooks/<study>/outputs``.

    Args:
        root: Repository root containing the ``notebooks`` directory.
        study: Study folder name under ``notebooks`` (e.g. ``studies_WB6``).
    """
    _check_name("study", study)
    return Path(root) / "notebooks" / study / "outputs"


def create_study_output(
    root: Path,
    study: str,
    notebook: str,
    descriptions: Path,
    variables: dict[str, str] | None = None,
) -> Path:
    """Create a fresh study run with a figure directory and image descriptions.

    Args:
        root: Repository root containing the ``notebooks`` directory.
        study: Study folder name under ``notebooks`` (e.g. ``studies_WB6``).
        notebook: Identifier for the notebook producing this run.
        descriptions: Markdown template, with ``$name`` substitutions if needed.
        variables: Values to substitute into the template.

    Returns:
        Path to the new run directory,
        ``<root>/notebooks/<study>/outputs/<notebook>/<timestamp>``. Figures belong in
        its ``figures`` directory.
    """
    _check_name("notebook", notebook)
    base = study_outputs_dir(root, study)
    text = Template(Path(descriptions).read_text(encoding="utf-8")).substitute(variables or {})
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = base / notebook / stamp
    (output / "figures").mkdir(parents=True, exist_ok=False)
    (output / "images.md").write_text(text, encoding="utf-8")
    return output


def _check_name(label: str, name: str) -> None:
    if not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
        raise ValueError(f"{label} must be a single directory name: {name!r}")
