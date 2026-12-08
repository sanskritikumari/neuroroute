"""A static page with every banner and badge state, both confidence bars, the metric cards and the review banner,
styled with the dashboard's stylesheet: the contrast audit checks states a mock demo run rarely reaches.

    python scripts/a11y/gallery.py --out /tmp/nr-gallery.html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def build() -> str:
    """The gallery page as HTML."""
    from ui import theme
    from ui.theme import STATES
    from ui.view import badge, banner, confidence_html, review_html

    parts = [banner(s, f"{s.upper()} banner", path="a path line", items=["an item"], body="Body text in the banner.",
                    why="The longer reasoning.") for s in STATES]
    parts.append("<p>" + " ".join(badge(s) for s in STATES) + "</p>")
    parts.append(confidence_html(0.95, 0.9) + confidence_html(0.4, 0.9))
    parts.append(review_html({"review": {"reason": "Long reason.", "confidence": 0.5, "threshold": 0.88,
                                         "risk_category": "medical"}}))
    parts.append('<div class="nr-meter">'
                 '<div class="nr-metric"><div class="k">Cost</div><div class="v nr-num">$0.0036</div><div class="s">sub</div></div>'
                 '<div class="nr-metric nr-st-saved"><div class="k">Saved</div><div class="v nr-num">$0.0061</div><div class="s">63% cheaper</div></div>'
                 '<div class="nr-metric nr-st-notice"><div class="k">Spent more</div><div class="v nr-num">$0.0010</div><div class="s">46% more</div></div></div>')
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{theme.css()} '
            f'body{{margin:0;padding:24px;background:var(--nr-color-bg);font-family:var(--nr-family-sans);}}</style></head>'
            f'<body class="stApp"><div class="stMarkdown">{"".join(parts)}</div></body></html>')


def main(argv: "list | None" = None) -> int:
    """Write the gallery page."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/nr-gallery.html")
    a = ap.parse_args(argv)
    Path(a.out).write_text(build(), encoding="utf-8")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
