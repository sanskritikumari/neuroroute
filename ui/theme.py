"""The single source of truth for NeuroRoute's look. No hex value appears anywhere else in the codebase.

    from ui import theme
    theme.COLOR["accent"]            # semantic roles: what a colour is FOR, not what it is
    theme.css()                      # the one <style> block app.py injects: CSS variables + ui/styles.css
    python -m ui.theme --write-config   # regenerate .streamlit/config.toml from these tokens
    python -m ui.theme --check          # contrast report for every text / background pair the UI uses

Palette: six named colours plus two derived from blackcurrant, the dark background and the card surface.
Every other colour below is MIXED from these (``mix``), so changing a palette entry restyles everything
consistently. The theme is dark: background = near-black, cards = surface, body text = almond cream, primary accent
= anzac. Status colours keep their usual meanings: green = done / confident (tom thumb), red = escalated /
contradicted / failed (persian plum), amber = needs review / budget / fallback (prairie sand and anzac).

Charts (eval/plots.py, scripts/bandit_regret.py) keep their own light, colour-blind-validated print palette
(``CHART``): they are PNGs for the README and print as well as the dashboard. It lives here too.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
STYLES = Path(__file__).with_name("styles.css")
STREAMLIT_CONFIG = ROOT / ".streamlit" / "config.toml"

# ----------------------------------------------------------------- palette
PALETTE = {
    "blackcurrant": "#44345F",
    "almond_cream": "#DFC9A0",
    "anzac": "#DFA651",
    "prairie_sand": "#9A461F",
    "persian_plum": "#6B1B34",
    "tom_thumb": "#2F4534",
    # derived from blackcurrant: the same hue, darker
    "near_black": "#1E1830",           # page background
    "surface": "#2A2142",              # cards, panels, the sidebar
}
_WHITE, _BLACK = "#FFFFFF", "#000000"     # only ever used as mixing endpoints


# ----------------------------------------------------------------- colour arithmetic
def rgb(hex_: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (r, g, b)."""
    h = hex_.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def to_hex(c: tuple) -> str:
    """(r, g, b) -> '#RRGGBB' (values clamped and rounded)."""
    return "#" + "".join(f"{max(0, min(255, round(v))):02X}" for v in c)


def mix(a: str, b: str, t: float) -> str:
    """``t`` of the way from colour ``a`` to colour ``b`` (0 = a, 1 = b), in sRGB."""
    ra, rb = rgb(a), rgb(b)
    return to_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


def lighten(c: str, t: float) -> str:
    """Mix toward white."""
    return mix(c, _WHITE, t)


def darken(c: str, t: float) -> str:
    """Mix toward black."""
    return mix(c, _BLACK, t)


def rgba(c: str, alpha: float) -> str:
    """CSS rgba() of a palette colour (for shadows and overlays)."""
    r, g, b = rgb(c)
    return f"rgba({r}, {g}, {b}, {alpha:g})"


def luminance(c: str) -> float:
    """WCAG relative luminance."""
    def ch(v: int) -> float:
        s = v / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    r, g, b = rgb(c)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two colours (1–21)."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# ----------------------------------------------------------------- semantic roles
P = PALETTE
COLOR = {
    # surfaces
    "bg": P["near_black"],
    "surface": P["surface"],
    "surface_raised": P["blackcurrant"],
    "border": mix(P["surface"], P["almond_cream"], 0.22),
    "border_strong": mix(P["surface"], P["almond_cream"], 0.45),
    # text
    "text": P["almond_cream"],
    "text_strong": lighten(P["almond_cream"], 0.55),
    "text_muted": mix(P["almond_cream"], P["surface"], 0.28),
    "text_faint": mix(P["almond_cream"], P["surface"], 0.5),
    # the brand accent
    "accent": P["anzac"],
    "accent_hover": lighten(P["anzac"], 0.15),
    "on_accent": P["near_black"],
    "accent_soft": mix(P["surface"], P["anzac"], 0.22),
    # status roles, aligned with STATES: success = done / cheap / saved (tom thumb), danger = high risk / review
    # (persian plum), warning = escalated (prairie sand)
    "success": P["tom_thumb"],
    "success_border": mix(P["tom_thumb"], P["almond_cream"], 0.4),
    "success_text": mix(P["tom_thumb"], _WHITE, 0.62),
    # status: danger (escalated, contradicted, failed, simulated warning)
    "danger": P["persian_plum"],
    "danger_border": mix(P["persian_plum"], P["anzac"], 0.45),
    "danger_text": mix(P["persian_plum"], _WHITE, 0.66),
    # status: warning (needs review, budget limited, fallback)
    "warning": P["prairie_sand"],
    "warning_border": P["anzac"],
    "warning_text": P["anzac"],
    # info (replay of a recorded answer)
    "info": P["blackcurrant"],
    "info_border": mix(P["blackcurrant"], P["almond_cream"], 0.5),
    "info_text": mix(P["blackcurrant"], _WHITE, 0.7),
    # fills
    "track": mix(P["surface"], P["almond_cream"], 0.14),     # empty gauge / bar track
}

# component accents (node cards' left border): told apart by hue, labelled by name everywhere
COMPONENT = {
    "small_llm": P["anzac"],
    "medium_llm": lighten(P["prairie_sand"], 0.25),
    "large_llm": lighten(P["persian_plum"], 0.35),
    "verifier": lighten(P["tom_thumb"], 0.35),
    "rag": lighten(P["blackcurrant"], 0.35),
    "calculator": lighten(P["blackcurrant"], 0.35),
    "vision": lighten(P["blackcurrant"], 0.35),
}

# ----------------------------------------------------------------- icons
# Every state has an icon. Each icon is defined ONCE, as polygons on a 24 × 24 grid (y down), and rendered three ways:
# inline SVG for HTML (``icon_svg``), a matplotlib marker for charts (``icon_path``), and a Unicode glyph for text that
# can't hold SVG (Graphviz labels, chart text). The icon always sits beside its text label: meaning never rests on
# colour, or on an icon, alone.
def _circle(cx: float, cy: float, r: float, n: int = 24, reverse: bool = False) -> list:
    import math
    pts = [(round(cx + r * math.cos(2 * math.pi * i / n), 2), round(cy + r * math.sin(2 * math.pi * i / n), 2))
           for i in range(n)]
    return pts[::-1] if reverse else pts


def _arc(cx: float, cy: float, r0: float, r1: float, a0: float, a1: float, n: int = 18) -> list:
    import math
    outer = [(cx + r1 * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r1 * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
             for i in range(n + 1)]
    inner = [(cx + r0 * math.cos(math.radians(a1 - (a1 - a0) * i / n)), cy + r0 * math.sin(math.radians(a1 - (a1 - a0) * i / n)))
             for i in range(n + 1)]
    return [(round(x, 2), round(y, 2)) for x, y in outer + inner]


ICONS = {   # name -> list of closed polygons (the second and later ones are holes, wound the other way)
    "check": [[(9, 16.2), (4.8, 12), (3.4, 13.4), (9, 19), (21, 7), (19.6, 5.6)]],
    "up": [[(12, 3), (4, 11), (9, 11), (9, 21), (15, 21), (15, 11), (20, 11)]],
    "down": [[(12, 21), (20, 13), (15, 13), (15, 3), (9, 3), (9, 13), (4, 13)]],
    "shield": [[(12, 1.5), (20.5, 4.8), (20.5, 11), (19.8, 14.4), (18.1, 17.4), (15.4, 20.1), (12, 22.5), (8.6, 20.1),
                (5.9, 17.4), (4.2, 14.4), (3.5, 11), (3.5, 4.8)],
               [(12, 5.2), (7, 7.1), (7, 11.2), (7.6, 13.9), (9, 16.3), (12, 18.6), (15, 16.3), (16.4, 13.9), (17, 11.2),
                (17, 7.1)]],
    "dot": [_circle(12, 12, 6)],
    "circle": [_circle(12, 12, 8), _circle(12, 12, 5.6, reverse=True)],
    "half": [_circle(12, 12, 8), _arc(12, 12, 0, 5.6, -90, 90)[::-1]],
    "reuse": [_arc(12, 12, 5.4, 8.2, -30, 250), [(16.2, 2.6), (21.8, 5.0), (17.2, 9.2)]],
    "cross": [[(19, 6.4), (17.6, 5), (12, 10.6), (6.4, 5), (5, 6.4), (10.6, 12), (5, 17.6), (6.4, 19), (12, 13.4),
               (17.6, 19), (19, 17.6), (13.4, 12)]],
    "warning": [[(12, 2), (23, 21), (1, 21)], [(11, 9), (11, 15), (13, 15), (13, 9)], [(11, 17), (11, 19), (13, 19), (13, 17)]],
    "ban": [_circle(12, 12, 9), _circle(12, 12, 6.6, reverse=True), [(16.6, 5.7), (18.3, 7.4), (7.4, 18.3), (5.7, 16.6)]],
    "square": [[(5, 5), (19, 5), (19, 19), (5, 19)]],
    "spark": [[(12, 2), (14, 10), (22, 12), (14, 14), (12, 22), (10, 14), (2, 12), (10, 10)]],
}
GLYPH = {"check": "✓", "up": "⬆", "down": "⬇", "shield": "⛨", "dot": "●", "circle": "○", "half": "◐", "reuse": "↺",
         "cross": "✗", "warning": "⚠", "ban": "⊘", "square": "■", "spark": "✦"}


def icon_svg(name: str, size: Optional[str] = None, title: Optional[str] = None) -> str:
    """The icon as inline SVG, filled with the surrounding text colour (currentColor); size defaults to SIZE["icon"]."""
    size = size or SIZE["icon"]
    d = " ".join("M" + " L".join(f"{x:g},{y:g}" for x, y in poly) + " Z" for poly in ICONS[name])
    label = f'<title>{title}</title>' if title else ""
    return (f'<svg class="nr-icon" viewBox="0 0 24 24" width="{size}" height="{size}" fill="currentColor" '
            f'fill-rule="evenodd" aria-hidden="{"false" if title else "true"}" focusable="false">{label}<path d="{d}"/></svg>')


def icon_path(name: str) -> "matplotlib.path.Path":  # noqa: F821  (imported lazily)
    """The icon as a matplotlib Path (for chart markers), centred on the origin, y up."""
    from matplotlib.path import Path as MPath

    verts, codes = [], []
    for poly in ICONS[name]:
        pts = [((x - 12) / 12, (12 - y) / 12) for x, y in poly]
        verts += pts + [pts[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


# ----------------------------------------------------------------- system states → colour + icon + label
# THE mapping (docs/design_system.md). Every place that shows a state (dashboard badges and banners, the execution
# graph, charts, the README media) takes fill, text, border, icon and label from here.
_A, _P = P["almond_cream"], P
STATES = {
    # easy / cheap path / cost saved: tom thumb, almond-cream text
    "cheap": {"fill": P["tom_thumb"], "text": _A, "border": mix(P["tom_thumb"], _A, 0.4), "icon": "down", "label": "cheap path"},
    "saved": {"fill": P["tom_thumb"], "text": _A, "border": mix(P["tom_thumb"], _A, 0.4), "icon": "down", "label": "cost saved"},
    # normal active node: blackcurrant fill, anzac border
    "active": {"fill": P["blackcurrant"], "text": _A, "border": P["anzac"], "icon": "dot", "label": "running"},
    # escalated: prairie sand, almond-cream text, up arrow (3.98:1: text on it is always bold and >= 19 px)
    # text: the strong almond-cream token (5.2:1); plain almond cream is only 3.98:1 on prairie sand, which passes
    # just for large text, and graph labels are scaled below that size on narrow panels (docs/accessibility.md)
    "escalated": {"fill": P["prairie_sand"], "text": COLOR["text_strong"],
                  "border": mix(P["prairie_sand"], P["anzac"], 0.55), "icon": "up", "label": "escalated"},
    # high risk / needs human review: persian plum, almond-cream text, shield
    "high_risk": {"fill": P["persian_plum"], "text": _A, "border": mix(P["persian_plum"], _A, 0.4), "icon": "shield",
                  "label": "high risk"},
    "review": {"fill": P["persian_plum"], "text": _A, "border": mix(P["persian_plum"], _A, 0.4), "icon": "shield",
               "label": "needs human review"},
    # verified / done: tom thumb, check
    "done": {"fill": P["tom_thumb"], "text": _A, "border": mix(P["tom_thumb"], _A, 0.4), "icon": "check", "label": "verified"},
    # primary buttons and highlights: anzac, near-black text
    "highlight": {"fill": P["anzac"], "text": P["near_black"], "border": P["anzac"], "icon": "spark", "label": "highlight"},
    "simulated": {"fill": P["anzac"], "text": P["near_black"], "border": P["anzac"], "icon": "warning", "label": "simulated"},
    # supporting states (not in the brief; built from the same tokens, never reusing a status colour's meaning)
    "pending": {"fill": P["surface"], "text": mix(_A, P["surface"], 0.28), "border": mix(P["surface"], _A, 0.45),
                "icon": "circle", "label": "pending", "dashed": True},
    "reused": {"fill": P["tom_thumb"], "text": _A, "border": mix(P["tom_thumb"], _A, 0.4), "icon": "reuse",
               "label": "reused (free)", "dashed": True},
    "error": {"fill": P["surface"], "text": _A, "border": mix(P["surface"], _A, 0.45), "icon": "cross", "label": "error"},
    "notice": {"fill": P["blackcurrant"], "text": _A, "border": P["anzac"], "icon": "warning", "label": "notice"},
    "contradicted": {"fill": P["persian_plum"], "text": _A, "border": mix(P["persian_plum"], _A, 0.4), "icon": "cross",
                     "label": "contradicted"},
}
for _k, _v in STATES.items():
    _v["glyph"] = GLYPH[_v["icon"]]
    # the state's colour as a MARK (line, arc, icon or text) on the dark page, where a dark fill would vanish
    _v["mark"] = _v["fill"] if contrast(_v["fill"], P["near_black"]) >= 3 else lighten(_v["fill"], 0.55 if _k != "escalated" else 0.35)

# execution-graph node status -> state
NODE_STATE = {"pending": "pending", "running": "active", "done": "done", "escalated": "escalated", "reused": "reused",
              "error": "error"}
# query difficulty / risk tier -> state (dashboard and charts)
TIER_STATE = {"easy": "cheap", "moderate": "active", "high_risk": "high_risk",
              "low": "cheap", "medium": "active", "high": "high_risk"}
# claim verdicts -> state
CLAIM_STATE = {"supported": "done", "partial": "notice", "unsupported": "pending", "contradicted": "contradicted"}

# graph node states → (fill, text, border), from STATES
STATE = {node: (STATES[st]["fill"], STATES[st]["text"], STATES[st]["border"]) for node, st in NODE_STATE.items()}

# ----------------------------------------------------------------- scales
# spacing: one 8px unit, in whole steps ("half" = 4px only for the gap between an icon and its word)
SPACE = {"0": "0", "half": "4px", "1": "8px", "2": "16px", "3": "24px", "4": "32px", "5": "40px", "6": "48px"}
RADIUS = {"sm": "6px", "md": "10px", "lg": "14px", "xl": "18px", "pill": "999px"}
SHADOW = {"none": "none",
          "sm": f"0 1px 2px {rgba(P['near_black'], 0.6)}",
          "md": f"0 4px 14px {rgba(P['near_black'], 0.55)}",
          "lg": f"0 10px 30px {rgba(P['near_black'], 0.6)}"}
# type: projector-sized, 18px body, headings 28-36px, nothing under 14px
FONT_SIZE = {"xs": "14px", "sm": "16px", "md": "18px", "lg": "20px", "xl": "24px", "2xl": "28px",
             "3xl": "32px", "4xl": "36px", "root": "18px"}
FONT_WEIGHT = {"regular": "400", "medium": "600", "bold": "700", "heavy": "800", "black": "900"}
# Inter for the UI, JetBrains Mono for numbers (cost, latency, counts); both fall back to the system's fonts offline
FONT_FAMILY = {"sans": "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
               "mono": "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"}
FONT_IMPORT = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900"
               "&family=JetBrains+Mono:wght@500;700&display=swap")
BORDER = {"thin": "1px", "md": "2px", "thick": "3px", "heavy": "4px", "top": "6px", "accent": "10px"}
# optical nudges below the 8px grid: focus-ring offsets, a badge's top margin, a chip's vertical padding
SPACE["hair"] = "2px"
RADIUS["xs"] = "2px"
# letter-spacing: tight for big numbers, snug for headings, wide / caps / wider for uppercase labels
TRACKING = {"tight": "-0.03em", "snug": "-0.015em", "wide": ".04em", "caps": ".05em", "wider": ".08em"}
# component dimensions (not spacing): controls, bars, dots, the logo, grid columns, the page width
SIZE = {"control": "48px", "track": "24px", "bar": "12px", "dot": "10px", "spinner": "16px", "logo": "46px",
        "query_box": "112px", "card_min": "262px", "card_col": "330px", "signal_col": "260px", "page_max": "1680px",
        "two_lines": "2.7em", "stage_label": "5.5em",
        "icon": "1.05em", "icon_tight": "1em", "icon_small": "0.95em", "icon_drop": "-0.15em"}
# how far elements move when they animate in (rise) or are hovered (lift)
MOTION = {"lift": "3px", "rise": "6px"}


def px(token: str) -> int:
    """A px token as an int, for APIs that take pixels (st.text_area height, the logo size)."""
    return int(round(float(token.removesuffix("px"))))


# the execution graph (Graphviz): font in points, strokes in points, spacing in inches, as Graphviz expects
GRAPH = {"font": "Helvetica",          # layout metrics: Graphviz sizes boxes with its own font tables
         "font_node": 18, "font_title": 17, "font_note": 16, "font_detail": 15, "font_small": 14,
         "pen_cluster": 1.5, "pen": 2.0, "pen_edge": 2.2, "pen_strong": 2.5, "pen_active": 3.0, "pen_escalate": 3.2,
         "pen_running": 4.5,
         "arrow": 0.9, "arrow_escalate": 1.0,
         "nodesep": 0.3, "ranksep": 0.4, "node_margin": "0.20,0.12", "cluster_margin": 14,
         "query_width": 0.95, "query_width_risk": 1.25}

# chart type and spacing (matplotlib, points): one scale for every PNG chart
CHART_FONT = {"headline": 13, "title": 11, "panel": 10, "label": 9, "annotation": 8.5, "note": 8, "small": 7.5,
              "tiny": 7}
CHART_SPACE = {"title_pad": 24, "line": 12, "panel_pad": 16, "badge_pad": 0.35}   # badge_pad: in font sizes

# README banner and demo-video cards: fixed 1600 px canvases, so a display type scale of their own
DISPLAY_FONT = {"sm": "20px", "md": "24px", "lg": "26px", "xl": "30px", "2xl": "34px", "3xl": "36px",
                "4xl": "54px", "5xl": "84px", "6xl": "92px"}
DISPLAY_SPACE = {"gutter": "80px", "card_max": "1300px", "tag_max": "1000px", "hero_logo": "220px"}

# ----------------------------------------------------------------- chart palette (dark, for the PNGs)
# Charts sit on the dashboard's near-black page with almond-cream text. The palette's own hues are too dark to read on
# that background (tom thumb is 1.6:1), so each series colour is the palette hue lifted in OKLCH: same hue, a set
# lightness L and at least chroma C. The (L, C) pairs were searched with the dataviz palette validator
# (scripts/validate_palette.py, dark mode, surface near-black, all pairs) and pass: colour-blind separation
# ΔE >= 9.3 (protan / deutan), normal-vision ΔE >= 20, contrast >= 3:1, lightness band and chroma floor, except anzac,
# which stays the exact token because it is NeuroRoute's colour everywhere (L 0.76, just above the band).
# Marker shape always differs too, and every series is labelled directly.


def _oklab(c: str) -> tuple[float, float, float]:
    """sRGB hex -> OKLab (L, a, b)."""
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(x / 255) for x in rgb(c))
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def lift(c: str, lightness: float, min_chroma: float) -> str:
    """The colour's hue at OKLCH lightness ``lightness`` and chroma at least ``min_chroma`` (clipped to sRGB)."""
    import math

    _, a, b = _oklab(c)
    hue, chroma = math.atan2(b, a), max(math.hypot(a, b), min_chroma)
    a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3

    def enc(v: float) -> float:
        v = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
        return max(0.0, min(1.0, v)) * 255
    return to_hex((enc(4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_),
                   enc(-1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_),
                   enc(-0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)))


def _alpha(c: str, a: float) -> str:
    """#RRGGBB + alpha as #RRGGBBAA (matplotlib reads it)."""
    return f"{c}{round(a * 255):02X}"


# the lifted hues, one per palette colour (name: OKLCH lightness, minimum chroma)
CHART_LIFT = {"tom_thumb": (0.62, 0.12), "persian_plum": (0.70, 0.20), "prairie_sand": (0.53, 0.14),
              "blackcurrant": (0.62, 0.18)}
SERIES = {name: lift(P[name], *lc) for name, lc in CHART_LIFT.items()}
SERIES["anzac"] = P["anzac"]

CHART = {
    "bg": P["near_black"], "ink": P["almond_cream"],
    "muted": _alpha(P["almond_cream"], 0.70),          # axis labels, notes
    "grid": _alpha(P["almond_cream"], 0.12),           # gridlines and spines at low opacity
    "frontier": _alpha(P["almond_cream"], 0.55),       # reference lines (frontier, diagonal, target zone edges)
    "recessive": mix(P["almond_cream"], P["near_black"], 0.55),     # ablation variants: muted so "full" reads first
    "simulated": STATES["simulated"]["fill"], "on_simulated": STATES["simulated"]["text"],
    # one fixed colour per system; NeuroRoute in anzac, the baselines in the lifted palette hues. The learned routers
    # are drawn as almond-cream outlines (no fill slot: almond is too close to anzac to be a second fill).
    "systems": {
        "neuroroute": SERIES["anzac"], "always_small": SERIES["tom_thumb"], "always_large": SERIES["persian_plum"],
        "fixed_rag_large": SERIES["prairie_sand"], "kitchen_sink": SERIES["blackcurrant"],
        "fixed_rag_medium": P["almond_cream"], "learned_router": P["almond_cream"],
        "neuroroute_learned": P["almond_cream"],
    },
    "outline": ("fixed_rag_medium", "learned_router", "neuroroute_learned"),
    # the bandit regret chart: one line per policy (dashes also mark the fixed, non-learning policies)
    "policies": {"LinUCB": SERIES["anzac"], "Thompson sampling": SERIES["blackcurrant"],
                 "ε-greedy (no context)": SERIES["tom_thumb"], "learned router (offline)": P["almond_cream"],
                 "rule-based router": SERIES["prairie_sand"], "best fixed rung (hindsight)": SERIES["persian_plum"],
                 "random": _alpha(P["almond_cream"], 0.45)},
}

# State colours carry the same meaning in the charts as on the dashboard: a risk tier is drawn in its state's hue
# (easy = tom thumb, moderate = blackcurrant, high risk = persian plum), lifted to read on the dark chart, always with
# that state's icon and label.
_STATE_HUE = {"cheap": "tom_thumb", "active": "blackcurrant", "high_risk": "persian_plum"}
CHART["tiers"] = {tier: SERIES[_STATE_HUE[st]] for tier, st in TIER_STATE.items()}
CHART["tier_icon"] = {tier: STATES[st]["icon"] for tier, st in TIER_STATE.items()}
CHART["tier_glyph"] = {tier: STATES[st]["glyph"] for tier, st in TIER_STATE.items()}
# the Pareto target zone is the "cost saved" region: a tom-thumb tint behind the data
CHART["zone"] = mix(P["near_black"], P["tom_thumb"], 0.55)


# ----------------------------------------------------------------- outputs
def _var(name: str) -> str:
    return "--nr-" + name.replace("_", "-")


def css_variables() -> str:
    """Every token as a CSS custom property on :root (colours, components, states, scales)."""
    out = {}
    out.update({_var(f"color-{k}"): v for k, v in COLOR.items()})
    out.update({_var(f"component-{k}"): v for k, v in COMPONENT.items()})
    for k, (fill, text, border) in STATE.items():
        out.update({_var(f"state-{k}-fill"): fill, _var(f"state-{k}-text"): text, _var(f"state-{k}-border"): border})
    for k, v in STATES.items():                       # the system states: .nr-st-<state> in ui/styles.css
        out.update({_var(f"st-{k}-fill"): v["fill"], _var(f"st-{k}-text"): v["text"], _var(f"st-{k}-border"): v["border"],
                    _var(f"st-{k}-mark"): v["mark"]})
    out.update({_var(f"space-{k}"): v for k, v in SPACE.items()})
    out.update({_var(f"radius-{k}"): v for k, v in RADIUS.items()})
    out.update({_var(f"shadow-{k}"): v for k, v in SHADOW.items()})
    out.update({_var(f"font-{k}"): v for k, v in FONT_SIZE.items()})
    out.update({_var(f"weight-{k}"): v for k, v in FONT_WEIGHT.items()})
    out.update({_var(f"family-{k}"): v for k, v in FONT_FAMILY.items()})
    out.update({_var(f"border-{k}"): v for k, v in BORDER.items()})
    out.update({_var(f"tracking-{k}"): v for k, v in TRACKING.items()})
    out.update({_var(f"size-{k}"): v for k, v in SIZE.items()})
    out.update({_var(f"motion-{k}"): v for k, v in MOTION.items()})
    return ":root {\n" + "\n".join(f"  {k}: {v};" for k, v in out.items()) + "\n}\n"


def css() -> str:
    """The single stylesheet app.py injects: the token variables, then ui/styles.css (which uses only variables)."""
    return f'@import url("{FONT_IMPORT}");\n' + css_variables() + STYLES.read_text(encoding="utf-8")


def streamlit_config_toml() -> str:
    """.streamlit/config.toml, generated from the tokens (Streamlit's own widgets: buttons, inputs, tabs, sliders)."""
    return f"""# GENERATED from ui/theme.py by `python -m ui.theme --write-config`. Do not edit: change the tokens there.
# Dark theme: near-black background, surface cards, almond-cream text, anzac accent.
[theme]
base = "dark"
primaryColor = "{COLOR['accent']}"
backgroundColor = "{COLOR['bg']}"
secondaryBackgroundColor = "{COLOR['surface']}"
textColor = "{COLOR['text']}"
font = "sans serif"
baseFontSize = 18          # Streamlit >= 1.46; older versions ignore it (ui/styles.css also scales text)

[client]
toolbarMode = "minimal"           # no developer menu or deploy button on the projector
showSidebarNavigation = false
showErrorDetails = "none"         # never a raw traceback: app.py logs errors and shows a friendly message
"""


# the text / background pairs the UI actually uses, with the minimum contrast each needs
# (4.5:1 for body text, 3:1 for large or bold text and UI marks, per WCAG 2.1 AA)
PAIRS = [
    ("body text on background", "text", "bg", 4.5),
    ("body text on cards", "text", "surface", 4.5),
    ("muted text on cards", "text_muted", "surface", 4.5),
    ("muted text on background", "text_muted", "bg", 4.5),
    ("faint text on cards (large only)", "text_faint", "surface", 3.0),
    ("text on raised surfaces", "text", "surface_raised", 4.5),
    ("accent on background", "accent", "bg", 4.5),
    ("accent on cards", "accent", "surface", 4.5),
    ("text on accent", "on_accent", "accent", 4.5),
    ("strong text on success", "text_strong", "success", 4.5),
    ("strong text on danger", "text_strong", "danger", 4.5),
    ("strong text on warning (large)", "text_strong", "warning", 3.0),
    ("success text on cards", "success_text", "surface", 4.5),
    ("danger text on cards", "danger_text", "surface", 4.5),
    ("warning text on cards", "warning_text", "surface", 4.5),
    ("info text on info", "info_text", "info", 4.5),
    ("warning text on background", "warning_text", "bg", 4.5),
    ("success text on background", "success_text", "bg", 4.5),
    ("danger text on background", "danger_text", "bg", 4.5),
]


def contrast_report() -> list[tuple[str, float, float, bool]]:
    """(pair, ratio, required, ok) for every pair in PAIRS, plus each graph state's text on its fill."""
    out = [(name, round(contrast(COLOR[a], COLOR[b]), 2), need, contrast(COLOR[a], COLOR[b]) >= need)
           for name, a, b, need in PAIRS]
    for k, v in STATES.items():
        need = 3.0 if v.get("large_text_only") else 4.5
        r = contrast(v["text"], v["fill"])
        out.append((f"state '{k}': text on fill" + (" (large / bold text only)" if need == 3.0 else ""), round(r, 2),
                    need, r >= need))
        m = contrast(v["mark"], P["near_black"])
        out.append((f"state '{k}': mark on the page", round(m, 2), 3.0, m >= 3.0))
        b = contrast(v["border"], P["near_black"])
        out.append((f"state '{k}': border on the page", round(b, 2), 1.5, b >= 1.5))
    return out


def main(argv: Optional[list] = None) -> int:
    """Command line: write the Streamlit config, or print the contrast report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-config", action="store_true", help="regenerate .streamlit/config.toml")
    ap.add_argument("--check", action="store_true", help="print the contrast report; exit 1 if any pair fails")
    a = ap.parse_args(argv)
    if a.write_config:
        STREAMLIT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        STREAMLIT_CONFIG.write_text(streamlit_config_toml(), encoding="utf-8")
        print(f"wrote {STREAMLIT_CONFIG}")
    if a.check or not a.write_config:
        rows = contrast_report()
        for name, r, need, ok in rows:
            print(f"  {'✓' if ok else '✗'} {r:5.2f} (≥ {need:g})  {name}")
        return 0 if all(r[3] for r in rows) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
