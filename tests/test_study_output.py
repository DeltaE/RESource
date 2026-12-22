"""Tests for reusable notebook study outputs."""

import pytest

from RESource.study import create_study_output


def test_study_runs_are_isolated_and_copy_descriptions(tmp_path):
    template = tmp_path / "descriptions.md"
    template.write_text("# Study\n\n## ${country}_map.png\nMap of ${country}.\n")
    first = create_study_output(
        tmp_path, "studies_Example", "cells", template, {"country": "Example"}
    )
    (first / "figures" / "Example_map.png").write_bytes(b"first")
    second = create_study_output(
        tmp_path, "studies_Example", "cells", template, {"country": "Example"}
    )
    assert first != second
    # Study outputs sit next to the notebook; results/ is kept for workflow outputs only.
    assert first.relative_to(tmp_path).parts[:4] == (
        "notebooks",
        "studies_Example",
        "outputs",
        "cells",
    )
    assert not (tmp_path / "results").exists()
    assert (first / "images.md").read_text() == "# Study\n\n## Example_map.png\nMap of Example.\n"
    assert (first / "figures" / "Example_map.png").read_bytes() == b"first"
    assert (second / "figures").is_dir()


@pytest.mark.parametrize("name", ["", ".", "..", "../escape", "a/b", r"a\b"])
def test_study_names_cannot_escape_output_directory(tmp_path, name):
    template = tmp_path / "descriptions.md"
    template.write_text("# Study")
    with pytest.raises(ValueError):
        create_study_output(tmp_path, name, "notebook", template)


def test_missing_template_variable_does_not_create_output(tmp_path):
    template = tmp_path / "descriptions.md"
    template.write_text("## ${missing}.png")
    with pytest.raises(KeyError):
        create_study_output(tmp_path, "study", "notebook", template)
    assert not (tmp_path / "notebooks").exists()
