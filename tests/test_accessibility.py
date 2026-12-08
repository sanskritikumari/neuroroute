"""Accessibility (docs/accessibility.md): contrast of every token pair the UI draws text with, the audit's
recorded results, focus rings, names and text alternatives."""
import json
import re
from pathlib import Path

from ui import theme

ROOT = Path(__file__).resolve().parent.parent
CSS = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")


def test_every_state_and_graph_chart_video_pair_passes():
    from scripts.a11y.static_pairs import pairs

    low = [r for r in pairs() if r["ratio"] < r["need"]]
    assert not low, low
    for name, st in theme.STATES.items():                       # every state's text, at any size
        assert theme.contrast(st["text"], st["fill"]) >= 4.5, name


def test_recorded_browser_audit_has_no_failures():
    d = json.loads((ROOT / "results" / "a11y_contrast.json").read_text(encoding="utf-8"))
    assert d["pairs"] and not [p for p in d["pairs"] if not p["pass"] and not p["disabled"]]
    assert not d["unnamed"] and not d["images"] and not d["svgs"]
    f = json.loads((ROOT / "results" / "a11y_focus.json").read_text(encoding="utf-8"))
    assert f["stops"] and not f["no_ring"] and not f["unnamed"]


def test_low_contrast_tokens_are_not_used_for_text():
    assert "--nr-color-text-faint" not in re.search(r"\.nr-off \.nr-sig-head \{[^}]*\}", CSS).group(0)
    assert re.search(r'stCaptionContainer"\][^{]*\{[^}]*text-muted[^}]*opacity: 1', CSS)    # no 60 % captions
    assert "opacity: .85" not in CSS                                                          # no faded text


def test_focus_is_visible_and_links_are_underlined():
    assert re.search(r"button:focus-visible[^{]*\{[^}]*outline: var\(--nr-border-thick\) solid var\(--nr-color-accent\)",
                     CSS, re.S)
    assert theme.BORDER["thick"] == "3px" and theme.SPACE["hair"] == "2px"                # a 3px ring, offset 2px
    assert "outline-offset: var(--nr-space-hair)" in CSS and 'stMain"]:focus-visible' in CSS
    assert re.search(r"\.stApp a[^{]*\{[^}]*text-decoration: underline", CSS)
    assert theme.contrast(theme.COLOR["accent"], theme.COLOR["bg"]) >= 3.0                   # the ring itself


def test_names_and_text_alternatives():
    js = (ROOT / "ui" / "a11y.js").read_text(encoding="utf-8")
    assert "settings sidebar" in js and 'input[type="file"]' in js and "setAttribute('alt'" in js
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "a11y.js" in src and "nr-sr-only" in src
    ns: dict = {}
    exec(src[src.index("CHART_ALT = {"):src.index("CHART_NAMES = {")], ns)                 # noqa: S102
    exec(src[src.index("CHART_NAMES = {"):src.index("}", src.index("CHART_NAMES = {")) + 1], ns)  # noqa: S102
    assert set(ns["CHART_NAMES"]) <= set(ns["CHART_ALT"])                                     # every chart described
    assert all(len(v) > 40 for v in ns["CHART_ALT"].values())
    svg = theme.icon_svg("check")
    assert 'aria-hidden="true"' in svg                                                       # icons sit beside words


def test_graph_has_a_text_version(tmp_path):
    import sys

    from tests import st_stub as st
    st.reset()
    old = sys.modules.get("streamlit")
    sys.modules["streamlit"] = st.module()
    try:
        st.CHOICES.update({"Mode": "mock"})
        st.CLICKS.update({"ex_🪜 Forced escalation"})
        st.run_app(ROOT / "app.py")
        out = st.texts()
    finally:
        if old is not None:
            sys.modules["streamlit"] = old
    assert 'class="nr-sr-only">The execution graph as text: Step 1' in out
