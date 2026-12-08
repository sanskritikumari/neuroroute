"""Render the README's mermaid architecture diagram as a dark, on-brand PNG for slides.

    npm install mermaid@11                       # once, in any folder
    python scripts/brand/render_architecture.py --mermaid-js path/to/node_modules/mermaid/dist/mermaid.min.js

Writes docs/assets/neuroroute-architecture.png (the diagram source is the README's ```mermaid block, so the slide
and the README never disagree). Colours come from ui/theme.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ui import theme  # noqa: E402

OUT = ROOT / "docs" / "assets" / "neuroroute-architecture.png"


def slide_layout(src: str, components: str = "none") -> str:
    """The same diagram laid out left to right for a 16:9 slide (the README keeps top to bottom). components="none"
    drops the Components box (the slide lists them in text) so the routing loop is large enough to read."""
    src = src.replace("flowchart TB", "flowchart LR", 1)
    if components == "none":
        src = re.sub(r"\n\s*subgraph K .*?\n\s*end\n?", "\n", src, flags=re.S)
        src = re.sub(r"\n\s*X <--> K", "", src)
        return src
    return src.replace("direction TB", f"direction {components}", 1)


# the slide version: the README diagram's routing loop, in eight short nodes, readable from the back of a room
SLIDE = """flowchart TB
    Q([Question]) --> C{"Semantic<br/>cache"}
    C -- "hit" --> A([Answer + trace])
    C -- "miss" --> E["<b>Estimator</b><br/>difficulty × risk"]
    E --> G["<b>Graph + budget</b><br/>only the nodes<br/>this query needs"]
    G --> X["<b>Executor</b>"]
    X --> K{"<b>Confident</b><br/>for its<br/>risk tier?"}
    K -- "yes" --> A
    K -- "no, or high risk" --> P["<b>Escalate</b><br/>one rung up,<br/>reuse results"]
    P --> X
    P -- "top rung, still unsure,<br/>high risk" --> H([Human review])
    A -.-> O["<b>Threshold<br/>optimizer</b>"] -.-> K
"""


def diagram_source() -> str:
    """The mermaid block from README.md."""
    m = re.search(r"```mermaid\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
    if not m:
        raise SystemExit("README.md has no ```mermaid block")
    return m.group(1)


def page(js: str, src: str) -> str:
    """A page that renders the diagram with the dashboard's dark palette."""
    c = theme.COLOR
    variables = {"darkMode": True, "background": c["bg"], "primaryColor": c["surface"], "primaryTextColor": c["text"],
                 "primaryBorderColor": c["accent"], "lineColor": c["accent"], "secondaryColor": c["surface_raised"],
                 "tertiaryColor": c["bg"], "clusterBkg": c["surface"], "clusterBorder": c["border_strong"],
                 "edgeLabelBackground": c["bg"], "fontFamily": theme.FONT_FAMILY["sans"], "fontSize": "22px"}
    cfg = {"startOnLoad": False, "theme": "base", "themeVariables": variables, "flowchart": {"htmlLabels": True}}
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{theme.css()}"
            f"body{{margin:0;background:{c['bg']};padding:var(--nr-space-4)}}</style></head><body>"
            f"<div id='d'></div><script>{js}</script><script>"
            f"mermaid.initialize({json.dumps(cfg)});"
            f"mermaid.render('g', {json.dumps(src)}).then(r => {{document.getElementById('d').innerHTML = r.svg;"
            f"document.title = 'done';}});</script></body></html>")


def main() -> int:
    """Render README's diagram to docs/assets/neuroroute-architecture.png."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mermaid-js", required=True, help="path to mermaid.min.js (npm install mermaid@11)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--components", default="slide", choices=("slide", "none", "TB", "LR"),
                    help="slide: the short slide diagram (default); none / TB / LR: the README diagram, without its "
                         "Components box or with it laid out that way")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    src = SLIDE if a.components == "slide" else slide_layout(diagram_source(), a.components)
    html = page(Path(a.mermaid_js).read_text(encoding="utf-8"), src)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 2600, "height": 1400}, device_scale_factor=2)
        pg.set_content(html)
        pg.wait_for_function("document.title === 'done'", timeout=60_000)
        pg.locator("#d svg").screenshot(path=a.out, omit_background=False)
        b.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
