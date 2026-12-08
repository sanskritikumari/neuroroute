"""The system-state mapping (docs/design_system.md): one colour, icon and label per state, used the same way in the
dashboard, the execution graph and the charts, and never colour alone."""
import re
from pathlib import Path

from ui import theme
from ui.theme import P, STATES, contrast, rgb

ROOT = Path(__file__).resolve().parent.parent


def _same(a: str, b: str) -> bool:
    return rgb(a) == rgb(b)


def test_states_match_the_spec() -> None:
    near_black = theme.COLOR["bg"]
    spec = {  # state: (fill, text, icon)
        "cheap": (P["tom_thumb"], P["almond_cream"], "down"),
        "saved": (P["tom_thumb"], P["almond_cream"], "down"),
        "active": (P["blackcurrant"], P["almond_cream"], "dot"),
        "escalated": (P["prairie_sand"], theme.COLOR["text_strong"], "up"),      # strong almond: 5.2:1 (a11y audit)
        "high_risk": (P["persian_plum"], P["almond_cream"], "shield"),
        "review": (P["persian_plum"], P["almond_cream"], "shield"),
        "done": (P["tom_thumb"], P["almond_cream"], "check"),
        "highlight": (P["anzac"], near_black, "spark"),
    }
    for name, (fill, text, icon) in spec.items():
        st = STATES[name]
        assert _same(st["fill"], fill) and _same(st["text"], text) and st["icon"] == icon, name
    assert _same(STATES["active"]["border"], P["anzac"])            # normal active node: anzac border


def test_every_state_has_icon_glyph_and_label() -> None:
    for name, st in STATES.items():
        assert st["icon"] in theme.ICONS and st["glyph"] and st["label"].strip(), name
        assert st["glyph"] == theme.GLYPH[st["icon"]]


def test_state_text_is_readable() -> None:
    for name, st in STATES.items():
        assert contrast(st["text"], st["fill"]) >= 4.5, name             # every state, at any text size
        assert contrast(st["mark"], theme.COLOR["bg"]) >= 3.0, name


def test_every_state_has_a_css_rule_and_escalated_text_is_bold() -> None:
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    for name in STATES:
        assert re.search(rf"\.nr-st-{name}\s*\{{[^}}]*--nr-st-{name.replace('_', '-')}-fill", css), name
    assert re.search(r"\.nr-st-escalated, \.nr-st-escalated \* \{[^}]*font-weight", css)


def test_badges_and_banners_carry_icon_and_words() -> None:
    from ui.view import badge, banner

    b = badge("escalated")
    assert "nr-st-escalated" in b and "<svg" in b and "escalated" in b
    h = banner("review", "NEEDS HUMAN REVIEW", path="why")
    assert "nr-st-review" in h and "<svg" in h and "NEEDS HUMAN REVIEW" in h and 'role="status"' in h


def test_graph_nodes_show_glyph_and_label() -> None:
    from ui.view import STATE_LABEL, _gl

    for node_state, st in theme.NODE_STATE.items():
        s = _gl(st, STATE_LABEL[node_state])
        assert s.startswith(STATES[st]["glyph"]) and STATE_LABEL[node_state] in s


def test_chart_tiers_take_the_state_hues() -> None:
    """Charts are dark, so a tier is its state's hue lifted to read on the chart background (same hue, readable)."""
    import math

    from eval import plots

    hue = {"cheap": "tom_thumb", "active": "blackcurrant", "high_risk": "persian_plum"}
    for tier, st in theme.TIER_STATE.items():
        c = plots.TIER_COLORS[tier]
        assert _same(c, theme.SERIES[hue[st]]) and plots.TIER_ICON[tier] == STATES[st]["icon"]
        assert contrast(c, theme.CHART["bg"]) >= 3.0
        (_, a1, b1), (_, a2, b2) = theme._oklab(c), theme._oklab(P[hue[st]])
        assert abs(math.degrees(math.atan2(b1, a1) - math.atan2(b2, a2))) < 12      # the palette's hue, kept


def test_design_system_doc_lists_every_state() -> None:
    doc = (ROOT / "docs" / "design_system.md").read_text(encoding="utf-8")
    for name, st in STATES.items():
        assert f"`{name}`" in doc and st["label"] in doc, name
