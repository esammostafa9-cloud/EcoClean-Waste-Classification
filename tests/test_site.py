"""Checks for the web demo in site/. The notebook test compares its answers with the Python model."""

import re
from pathlib import Path

import pytest

from tools.build_hf_space import adapt_page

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


def test_hugging_face_pages():
    for page in PAGES:
        html = adapt_page(page.read_text(encoding="utf-8"))
        assert "connect-src 'self' https://*.hf.co;" in html
        assert "font-src 'self' https://*.hf.co;" in html
        assert "script-src 'self';" in html
        assert '<script src="space.js" defer></script>' in html


def test_try_page_preloads_its_modules():
    # A private Hugging Face Space refuses files that a script asks for, so the page has to ask for them.
    html = (SITE / "try.html").read_text(encoding="utf-8")
    for module in re.findall(r'from "\./([^"]+)"', (SITE / "app.js").read_text(encoding="utf-8")):
        assert f'<link rel="modulepreload" href="{module}">' in html
