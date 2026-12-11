"""Render pandoc citations in a study note as numbered Vancouver links plus a numbered reference list.

GitHub and editor previews show ``[@key]`` and pandoc's ``::: {#refs}`` block as raw text.
This script makes the note readable there:

1. Citations rendered by an earlier run carry their keys in a hidden comment, e.g.
   ``\\[[1](#ref-a)–[3](#ref-c)\\]<!--cite: @a; @b; @c-->``. They are turned back into
   ``[@a; @b; @c]`` first, so a re-run renumbers everything together when citations are
   added, moved or removed (Vancouver ranges such as 1–3 cannot be read back otherwise).
2. Every ``[@key; @key2]`` group is rendered with pandoc citeproc and the CSL style
   (default: Elsevier NLM/Vancouver, citation-sequence, packaged in ``assets/csl/``), with
   ``link-citations``: numbers follow the order of first citation and link to the list.
3. Everything after the last ``# References`` heading is replaced by the numbered list,
   one paragraph per entry starting with ``<a id="ref-<key>"></a>``.

Only plain citation groups are supported (no locators, prefixes or suffixes); the
script stops with an error on anything else. Requires pandoc on PATH.

Usage (from the repository root):

    uv run python -m RESource.citations NOTE.md REFERENCES.bib [--csl FILE] [--check]

``--check`` changes nothing and exits with status 1 if the note is not up to date.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REFS_HEADING = "# References"
DEFAULT_CSL = Path(__file__).resolve().parent / "assets" / "csl" / "elsevier-vancouver.csl"
KEY = r"[\w:.-]+"
# A source citation group: [@a] or [@a; @b].
GROUP = re.compile(r"\[(?=[^\]\[]*@)([^\]\[]*)\]")
PLAIN_GROUP = re.compile(rf"@{KEY}(?:;\s*@{KEY})*")
# A rendered group with its hidden key record.
RENDERED = re.compile(rf"\\\[[^\n]*?\\\]<!--cite: (@{KEY}(?:; @{KEY})*)-->")
# Legacy author-year rendering: ([Text](#ref-a); [Text](#ref-b))
LINK = rf"\[[^\]\[]+\]\(#ref-({KEY})\)"
AUTHOR_YEAR = re.compile(rf"\(({LINK}(?:; {LINK})*)\)")


def unrender(text: str) -> str:
    """Turn rendered citations (numbered or the older author-year form) back into ``[@...]``."""
    text = RENDERED.sub(lambda m: f"[{m.group(1)}]", text)
    return AUTHOR_YEAR.sub(
        lambda m: (
            "[" + "; ".join(f"@{k}" for k in re.findall(rf"\(#ref-({KEY})\)", m.group(0))) + "]"
        ),
        text,
    )


def body_of(text: str) -> str:
    """The note up to and including the last ``# References`` heading."""
    i = text.rfind("\n" + REFS_HEADING + "\n")
    if i >= 0:
        return text[: i + 1 + len(REFS_HEADING)]
    if text.rstrip().endswith("\n" + REFS_HEADING):
        return text.rstrip()
    raise SystemExit(f"no '{REFS_HEADING}' heading found")


def render(text: str, bib: Path, csl: Path) -> str:
    body = unrender(body_of(text))
    groups = list(
        dict.fromkeys(m.group(0) for m in GROUP.finditer(body))
    )  # order of first citation
    for g in groups:
        if not PLAIN_GROUP.fullmatch(g[1:-1].strip()):
            raise SystemExit(f"unsupported citation (locator, prefix or suffix): {g}")
    src = "\n\n".join(f"CITEGROUP{i} {g}" for i, g in enumerate(groups)) + f"\n\n{REFS_HEADING}\n"
    run = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown",
            "-t",
            "gfm",
            "--wrap=none",
            "--citeproc",
            "--bibliography",
            str(bib),
            "--csl",
            str(csl),
            "-M",
            "link-citations=true",
        ],
        input=src,
        capture_output=True,
        text=True,
        check=True,
    )
    if "[WARNING]" in run.stderr:
        raise SystemExit(run.stderr)
    out = run.stdout
    rendered = {}
    for i, g in enumerate(groups):
        m = re.search(rf"^CITEGROUP{i} (.*)$", out, flags=re.M)
        if m is None:
            raise SystemExit(f"pandoc did not render {g}")
        keys = "; ".join(re.findall(rf"@({KEY})", g))
        rendered[g] = (
            _clean(m.group(1).strip())
            + "<!--cite: "
            + "; ".join(f"@{k}" for k in keys.split("; "))
            + "-->"
        )
    entries = re.findall(
        r'<div id="(ref-[^"]+)" class="csl-entry">\s*(.*?)\s*</div>', out, flags=re.S
    )
    cited = {k for g in groups for k in re.findall(rf"@({KEY})", g)}
    missing = cited - {e[0][4:] for e in entries}
    if missing:
        raise SystemExit(f"keys not in {bib}: {sorted(missing)}")
    body = GROUP.sub(lambda m: rendered[m.group(0)], body)
    refs = "\n\n".join(f'<a id="{k}"></a>{_entry(v)}' for k, v in entries)
    return body + "\n\n" + refs + "\n"


def _clean(s: str) -> str:
    """Drop citeproc's nocase spans (they can nest)."""
    while '<span class="nocase">' in s:
        s = re.sub(r'<span class="nocase">([^<]*)</span>', r"\1", s)
    return s


def _entry(s: str) -> str:
    """Flatten citeproc's left-margin / right-inline spans into '\\[n\\] text'."""
    s = re.sub(r'<span class="csl-left-margin">(.*?)\s*</span>', r"\1 ", s, flags=re.S)
    s = re.sub(r'<span class="csl-right-inline">(.*)</span>', r"\1", s, flags=re.S)
    return _clean(s).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("note", type=Path)
    ap.add_argument("bib", type=Path)
    ap.add_argument(
        "--csl", type=Path, default=DEFAULT_CSL, help="CSL style (default: Elsevier Vancouver)"
    )
    ap.add_argument(
        "--check", action="store_true", help="report only; exit 1 if the note would change"
    )
    a = ap.parse_args()
    old = a.note.read_text(encoding="utf-8")
    new = render(old, a.bib, a.csl)
    if a.check:
        print("up to date" if new == old else "citations need re-rendering")
        sys.exit(0 if new == old else 1)
    if new != old:
        a.note.write_text(new, encoding="utf-8")
    n = len(re.findall(r'<a id="ref-', new))
    print(f"{a.note}: {n} numbered references")


if __name__ == "__main__":
    main()
