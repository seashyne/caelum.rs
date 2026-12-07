#!/usr/bin/env python3
"""Assemble the GitHub Pages copy of the site.

The pages are also embedded in the `caelum-cli` binary: the somtum page at
`/somtum`, where the header links to the local `/docs` page and the chat UI at
`/`. Those routes do not exist on Pages, so this build rewrites the three
header links to their GitHub equivalents and lays the files out under the
project-site prefix:

    _site/index.html          the caelum.rs home page
    _site/home.css
    _site/somtum/index.html   the somtum page, header links rewritten
    _site/somtum/somtum.css
    _site/shared/theme.css    what ./shared/theme.css resolves to

The home page is written for Pages directly (relative links, no /docs route),
so it is copied as is.

Usage: python web/somtum/build_pages.py [OUT_DIR]   (default: _site)
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB = HERE.parent

# (source text, replacement, what it does) — every one must match, so a change
# to the page's header fails the build instead of publishing stale links.
REWRITES = [
    (
        '<a href="/somtum" class="brand-wrap">',
        '<a href="./" class="brand-wrap">',
        "brand links to the site root",
    ),
    (
        '<a href="/docs" class="theme-toggle-btn">',
        '<a href="https://github.com/seashyne/caelum.rs/blob/main/crates/caelum-ocr/README.md" class="theme-toggle-btn">',
        "Docs points at the OCR README",
    ),

]

CHAT_ANCHOR = re.compile(r'<a href="/" class="theme-toggle-btn" id="nav-chat">.*?</a>', re.S)

# The home link points at the app root in the binary; on Pages the site root is
# one level up from /somtum/.
HOME_LINK = re.compile(r'<a href="/" class="theme-toggle-btn" id="nav-home">')

GITHUB_ANCHOR = """<a href="https://github.com/seashyne/caelum.rs" class="theme-toggle-btn" id="nav-chat">
        <svg class="icon icon-solid" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.23-1.28-5.23-5.7 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11 11 0 0 1 5.79 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.43-2.69 5.41-5.25 5.69.41.36.78 1.06.78 2.14 0 1.55-.01 2.8-.01 3.18 0 .31.21.68.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/></svg>
        <span>GitHub</span>
      </a>"""


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_site"
    if out.exists():
        shutil.rmtree(out)
    (out / "somtum").mkdir(parents=True)
    (out / "shared").mkdir()

    home = WEB / "home"
    shutil.copy2(home / "index.html", out / "index.html")
    shutil.copy2(home / "home.css", out / "home.css")

    html = (HERE / "index.html").read_text(encoding="utf-8")
    for old, new, what in REWRITES:
        if old not in html:
            print(f"build_pages: header changed, cannot rewrite: {what}", file=sys.stderr)
            return 1
        html = html.replace(old, new, 1)

    html, n = CHAT_ANCHOR.subn(GITHUB_ANCHOR, html)
    if n != 1:
        print("build_pages: cannot find the chat link to rewrite", file=sys.stderr)
        return 1

    html, n = HOME_LINK.subn('<a href="../" class="theme-toggle-btn" id="nav-home">', html)
    if n != 1:
        print("build_pages: cannot find the home link to rewrite", file=sys.stderr)
        return 1

    (out / "somtum" / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(HERE / "somtum.css", out / "somtum" / "somtum.css")
    shutil.copy2(WEB / "shared" / "theme.css", out / "shared" / "theme.css")
    print(f"build_pages: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
