"""Checks for the web demo in site/. The notebook test compares its answers with the Python model."""

import re
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "site"
PAGES = sorted(SITE.glob("*.html"))


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_links_resolve(page):
    html = page.read_text(encoding="utf-8")
    for link in re.findall(r'(?:href|src)="([^"]+)"', html):
        if link.startswith("https://"):
            continue
        name, _, anchor = link.partition("#")
        target = SITE / name if name else page
        assert target.is_file(), link
        if anchor:
            assert f'id="{anchor}"' in target.read_text(encoding="utf-8"), link


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_can_only_contact_its_own_site(page):
    html = page.read_text(encoding="utf-8")
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html).group(1)
    rules = dict(rule.strip().split(" ", 1) for rule in policy.split(";"))
    assert rules["default-src"] == "'none'"
    assert rules["script-src"] == rules["style-src"] == rules["connect-src"] == "'self'"
    # The policy blocks inline code, so any left in the page would silently not work.
    assert not re.search(r"<script(?![^>]*\ssrc=)|<style|\s(?:style|on\w+)=", html)
