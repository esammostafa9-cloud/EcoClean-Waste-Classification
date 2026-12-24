"""Build a folder that can be uploaded to Hugging Face as a Static Space.

    python tools/build_hf_space.py

Run tools/export_web_model.py first, because the Space includes the converted model.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
SPACE = ROOT / "outputs" / "huggingface-space"
REPO = "https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification"

README = f"""---
title: EcoClean Demo
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: "Demo: is this waste organic or recyclable?"
---

# EcoClean demo

Choose a photo of waste and the model says whether it is **organic** or **recyclable**. It runs in your
browser with TensorFlow.js, so the photo is not uploaded.

This is a demo and learning project. The model got 93.9% of 198 test photos right (95% CI 90.4–97.0%). Most of
its training photos show products on plain backgrounds, so expect more mistakes on cluttered photos. It is not
a guide to local recycling rules.

Code, training notebook and results: {REPO}

The MIT license covers the code. The dataset (CC BY-SA 4.0), the VGG16 weights (CC BY 4.0), TensorFlow.js and
the font have their own licenses, listed in `THIRD_PARTY_NOTICES.md`.
"""


# While a Space is private, Hugging Face puts a temporary pass in the address of the first page. Its cookie is
# not sent inside the Space's frame, so without the pass in its own address the second page cannot load its
# files.
KEEP_PASS = """// While this Space is private, keep Hugging Face's viewing pass when moving between its pages.
const pass = new URLSearchParams(location.search).get("__sign");
if (pass) {
  for (const link of document.links) {
    if (link.origin === location.origin) link.search = new URLSearchParams({ __sign: pass });
  }
}
"""


def adapt_page(html: str) -> str:
    """Allow Hugging Face's CDN, which serves the large and binary files, and add the script above."""
    for rule in ("font-src 'self'", "connect-src 'self'"):
        if html.count(rule) != 1:
            raise ValueError(f"Expected one {rule} rule")
        html = html.replace(rule, f"{rule} https://*.hf.co")
    if html.count("</head>") != 1:
        raise ValueError("Expected one </head>")
    html = html.replace("</head>", '<script src="space.js" defer></script>\n</head>')
    return html.replace(
        "<!-- Only files from this site may load",
        "<!-- Only files from this site and Hugging Face's file storage may load",
    )


def build(space: Path = SPACE) -> Path:
    if not (SITE / "model" / "weights.bin").exists():
        raise SystemExit("site/model/ is missing. Run tools/export_web_model.py first.")
    if space.exists():
        shutil.rmtree(space)
    shutil.copytree(SITE, space)
    for page in space.glob("*.html"):
        page.write_text(adapt_page(page.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    (space / "space.js").write_text(KEEP_PASS, encoding="utf-8", newline="\n")
    (space / "README.md").write_text(README, encoding="utf-8", newline="\n")
    shutil.copy(ROOT / "LICENSE", space)
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    notices = notices.replace("](site/", "](").replace("](docs/", f"]({REPO}/blob/main/docs/")
    (space / "THIRD_PARTY_NOTICES.md").write_text(notices, encoding="utf-8", newline="\n")
    return space


if __name__ == "__main__":
    print(f"Ready to upload: {build()}")
