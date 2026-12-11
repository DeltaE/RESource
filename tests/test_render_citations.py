"""Study-note citation rendering: numbered Vancouver links that survive re-runs."""

import importlib.util
import re
import shutil
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "studies/2026-WB6/scripts/render_citations.py"
spec = importlib.util.spec_from_file_location("render_citations", SCRIPT)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

pytestmark = pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")

BIB = """
@misc{b, author = {Beta, B}, title = {Second}, year = {2020}}
@misc{a, author = {Alpha, A}, title = {First in {Kosovo}}, year = {2021}}
@misc{c, author = {Gamma, C}, title = {Third}, year = {2022}}
@misc{d, author = {Delta, D}, title = {Fourth}, year = {2023}}
"""


def _render(tmp_path, text):
    bib = tmp_path / "refs.bib"
    bib.write_text(BIB)
    return rc.render(text, bib, rc.DEFAULT_CSL), bib


def test_numbers_follow_first_citation_and_link_to_entries(tmp_path):
    out, _ = _render(tmp_path, "Text [@a] then [@b; @a].\n\n# References\n")
    assert "\\[[1](#ref-a)\\]<!--cite: @a-->" in out
    assert re.findall(r'<a id="ref-(\w)"></a>\\\[(\d)\\\]', out) == [("a", "1"), ("b", "2")]
    assert "First in Kosovo" in out  # braces in the .bib keep proper nouns capitalised


def test_rerun_is_stable_and_renumbers_after_new_citation(tmp_path):
    out, bib = _render(tmp_path, "X [@b; @c; @d].\n\n# References\n")
    assert rc.render(out, bib, rc.DEFAULT_CSL) == out  # range 1–3 is read back from the hidden keys
    added = out.replace("X ", "Y [@a]. X ", 1)
    again = rc.render(added, bib, rc.DEFAULT_CSL)
    assert re.findall(r'<a id="ref-(\w)"></a>', again) == ["a", "b", "c", "d"]


def test_locators_and_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _render(tmp_path, "See [@a, p. 4].\n\n# References\n")
    with pytest.raises(SystemExit):
        _render(tmp_path, "See [@zzz].\n\n# References\n")
