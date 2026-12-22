"""The Dash shows the website's logo; its packaged copies must not drift from it."""

import json
import re
from pathlib import Path

import pytest

from RESource.dash.build import _LOGOS, build_dashboard

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("theme", "website"), [("dark", "resource-morph.svg"), ("light", "resource-morph-light.svg")]
)
def test_dash_logo_is_the_website_logo(theme, website, tmp_path) -> None:
    source = (ROOT / "docs/source/_static/brand" / website).read_text(encoding="utf-8")
    packaged = ROOT / "src/RESource/assets/logo" / _LOGOS[theme]
    assert packaged.read_text(encoding="utf-8") == source
    page = build_dashboard(tmp_path / "dash.html").read_text(encoding="utf-8")
    block = re.search(r'id="logo-svgs">(.*?)</script>', page, re.S).group(1)
    assert json.loads(block)[theme] == source
    # RD.logoFull hides the wordmark and crops the canvas by these two strings
    assert source.count('<g class="name">') == source.count('viewBox="0 0 520 520"') == 1
