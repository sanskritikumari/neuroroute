"""Text/background pairs the browser audit cannot read as DOM text: Graphviz labels (drawn as SVG by the graph
renderer), the matplotlib charts (PNG) and the demo video's title / closing cards. Each is computed from the tokens
the code actually uses, with the size class it is drawn at."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _blend(fg: str, bg: str) -> str:
    """#RRGGBBAA over an opaque background, as #RRGGBB (charts use alpha text)."""
    from ui.theme import mix

    if len(fg) == 9:
        return mix(bg, fg[:7], int(fg[7:], 16) / 255)
    return fg


def pairs() -> list[dict]:
    """[{surface, element, fg, bg, size, ratio, need}] for the graph, the charts and the video cards."""
    from ui import theme
    from ui.theme import CHART, COLOR, STATES, contrast
    from ui.view import STATE_STYLE

    rows = []

    def add(surface: str, element: str, fg: str, bg: str, large: bool) -> None:
        f = _blend(fg, bg)
        rows.append({"surface": surface, "element": element, "fg": fg, "bg": bg, "size": "large" if large else "normal",
                     "ratio": round(contrast(f, bg), 2), "need": 3.0 if large else 4.5})

    page = COLOR["bg"]
    # execution graph: node labels can be scaled below large-text size when a graph is wide, so all count as normal
    for st, (fill, text, *_rest) in STATE_STYLE.items():
        add("graph", f"node label · {st}", text, fill, False)
    for s in ("high_risk", "highlight", "escalated", "review", "done"):
        add("graph", f"query / escalate / answer node · {s}", STATES[s]["text"], STATES[s]["fill"], False)
    add("graph", "answer node · not confident", COLOR["text_strong"], COLOR["surface"], False)
    add("graph", "step cluster label, edge label", COLOR["text"], page, False)
    add("graph", "SIMULATED graph label", STATES["simulated"]["mark"], page, False)
    # charts (PNG, near-black background)
    add("charts", "titles, labels, values", CHART["ink"], CHART["bg"], False)
    add("charts", "axis labels, tick labels, notes", CHART["muted"], CHART["bg"], False)
    add("charts", "label inside the target zone", CHART["ink"], CHART["zone"], False)
    add("charts", "SIMULATED badge", CHART["on_simulated"], CHART["simulated"], True)
    # demo video cards (scripts/demo/film.py)
    add("video", "title, commands", COLOR["text_strong"], page, True)
    add("video", "tagline, footnote", COLOR["text_muted"], page, False)
    add("video", "make api / docker (accent)", COLOR["accent"], page, False)
    add("video", "commands box", COLOR["text_strong"], COLOR["surface"], False)
    add("video", "SIMULATED demo badge", STATES["simulated"]["text"], STATES["simulated"]["fill"], True)
    add("video", "caption bar", COLOR["text_strong"], COLOR["surface"], True)
    return rows


if __name__ == "__main__":
    for r in pairs():
        flag = "ok " if r["ratio"] >= r["need"] else "LOW"
        print(f"{flag} {r['ratio']:>5}:1 (need {r['need']}) {r['surface']:6} {r['element']}: {r['fg']} on {r['bg']}")
