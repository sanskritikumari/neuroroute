"""ui/theme.py is the single source of truth for colours: guards that keep it that way."""
import re
from pathlib import Path

import pytest

from ui import theme

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"(?<![\w&])#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})(?![\w])")
CODE = {".py", ".css", ".toml", ".sh", ".yml", ".yaml", ".js", ".html", ".cfg", ".ini", ".json"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "cache", "logs", "results", "node_modules", ".pytest_cache",
             "data", "eval"}          # data / eval / results hold datasets and outputs, not code that styles anything
ALLOWED = {ROOT / "ui" / "theme.py", ROOT / ".streamlit" / "config.toml"}   # the source, and its generated output


def code_files() -> list:
    out = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_file() and p.suffix in CODE and not (set(rel.parts[:-1]) & SKIP_DIRS):
            out.append(p)
    # eval/*.py and the dataset builders are code: check them too
    out += [p for p in (ROOT / "eval").glob("*.py")]
    return out


def test_no_hex_colour_outside_theme():
    hits = []
    for p in code_files():
        if p in ALLOWED:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if HEX.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
    assert not hits, "hex colours outside ui/theme.py (import them from there):\n" + "\n".join(hits)


def test_the_guard_itself_catches_a_hex():
    h = "#"                                     # built, not written, so this file passes its own guard
    assert HEX.search(f'color = "{h}1A2B3C"') and HEX.search(f"fill:{h}fff;")
    assert not HEX.search(f"issue {h}12345") and not HEX.search(f"see {h}12")


# the specified tokens, as RGB (so this file passes its own no-hex guard)
SPEC = {"blackcurrant": (0x44, 0x34, 0x5F), "almond_cream": (0xDF, 0xC9, 0xA0), "anzac": (0xDF, 0xA6, 0x51),
        "prairie_sand": (0x9A, 0x46, 0x1F), "persian_plum": (0x6B, 0x1B, 0x34), "tom_thumb": (0x2F, 0x45, 0x34),
        "near_black": (0x1E, 0x18, 0x30), "surface": (0x2A, 0x21, 0x42)}


def test_palette_is_exactly_the_specified_tokens():
    assert {k: theme.rgb(v) for k, v in theme.PALETTE.items()} == SPEC


def test_dark_theme_roles():
    c = theme.COLOR
    assert [theme.rgb(c[k]) for k in ("bg", "surface", "text", "accent")] == \
        [SPEC["near_black"], SPEC["surface"], SPEC["almond_cream"], SPEC["anzac"]]
    # the derived background and surface keep blackcurrant's hue, darker
    import colorsys
    hue = lambda h: colorsys.rgb_to_hls(*[v / 255 for v in theme.rgb(h)])[0]   # noqa: E731
    for k in ("near_black", "surface"):
        assert abs(hue(theme.PALETTE[k]) - hue(theme.PALETTE["blackcurrant"])) < 0.03
        assert theme.luminance(theme.PALETTE[k]) < theme.luminance(theme.PALETTE["blackcurrant"])


def test_every_text_pair_meets_wcag_contrast():
    bad = [r for r in theme.contrast_report() if not r[3]]
    assert not bad, bad


def test_streamlit_config_is_generated_from_the_tokens():
    assert (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8") == theme.streamlit_config_toml(), \
        "run: python -m ui.theme --write-config"


def test_styles_css_uses_only_defined_variables_and_no_colour_literals():
    css = theme.STYLES.read_text(encoding="utf-8")
    body = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    assert not HEX.search(body)
    assert not re.search(r"\brgba?\(|\bhsla?\(|:\s*(white|black|red|green|blue|gray|grey)\b", body, re.I)
    defined = set(re.findall(r"(--nr-[\w-]+):", theme.css_variables()))
    used = set(re.findall(r"var\((--nr-[\w-]+)\)", body))
    assert used and not used - defined, f"undefined variables: {sorted(used - defined)}"


def test_scales_are_defined():
    for scale in (theme.SPACE, theme.RADIUS, theme.SHADOW, theme.FONT_SIZE):
        assert len(scale) >= 4
    assert "--nr-space-4" in theme.css_variables() and "--nr-radius-lg" in theme.css_variables()
    assert "--nr-shadow-md" in theme.css_variables() and "--nr-font-xl" in theme.css_variables()


def test_app_injects_one_style_block_from_the_theme():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert src.count("<style>") == 1 and "theme.css()" in src


@pytest.mark.parametrize("a,b,t,expect", [((0, 0, 0), (255, 255, 255), 0.5, (128, 128, 128)),
                                            ((68, 52, 95), (68, 52, 95), 0.3, (68, 52, 95))])
def test_mix(a, b, t, expect):
    assert theme.rgb(theme.mix(theme.to_hex(a), theme.to_hex(b), t)) == expect


def test_projector_type_and_spacing_scales():
    px = {k: int(v[:-2]) for k, v in theme.FONT_SIZE.items()}
    assert px["root"] == px["md"] == 18 and min(px.values()) >= 14          # 18px body, nothing tiny
    assert 28 <= px["2xl"] and px["4xl"] <= 36                              # headings 28-36px
    steps = [int(v[:-2]) for k, v in theme.SPACE.items() if k not in ("0", "half", "hair")]   # half / hair: icon gaps, focus offsets
    assert steps and all(v % 8 == 0 for v in steps)                         # one 8px grid
    assert "Inter" in theme.FONT_FAMILY["sans"] and "monospace" in theme.FONT_FAMILY["mono"]
    assert theme.css().startswith("@import") and "family=Inter" in theme.css()


def test_header_two_panels_and_no_streamlit_chrome():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'class="nr-header"' in src and 'badge("simulated", f"{SIMULATED_LABEL} MODE")' in src
    assert 'badge("done", "LIVE"' in src and "nr-tagline" in src
    assert "st.columns([5, 7]" in src and "controls()" in src and "show_result()" in src
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    for chrome in ("#MainMenu", "footer", "stToolbar", "stDecoration", "stAppDeployButton"):
        assert chrome in css
    assert 'toolbarMode = "minimal"' in theme.streamlit_config_toml()


# ----------------------------------------------------------------- no font size or spacing literal outside the theme
LENGTH = re.compile(r"(?<![\w#.-])-?\d*\.?\d+(px|rem|em|pt)\b")
# the screen-reader-only rule is the standard 1px clip technique, not a visual size
CSS_ALLOWED = {".nr-sr-only"}


def _css_rules_without_comments(text: str) -> list[str]:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return [r for r in text.split("}") if r.strip()]


def test_styles_css_has_no_raw_length():
    bad = [r.strip()[:90] for r in _css_rules_without_comments((ROOT / "ui" / "styles.css").read_text())
           if LENGTH.search(r) and not any(a in r for a in CSS_ALLOWED)]
    assert not bad, "raw px/rem/em in ui/styles.css (use a var(--nr-…) token):\n" + "\n".join(bad)


# Python files that draw UI or charts: a numeric font size, stroke or gap must come from ui/theme.py
PY_LITERALS = {
    "ui/view.py": r"fontsize=\d|penwidth=\d|point-size=\"\d|arrowsize=\d|margin=\d|nodesep=\d|ranksep=\d|"
                  r"fontname=\"[A-Z]|\"\d*\.?\d+(px|em|rem)\"",
    "app.py": r"height=\d{2,}|header_mark\(\d",
    "eval/plots.py": r"fontsize=\d|labelsize=\d|pad=\d{2}",
    "scripts/adaptive_vs_static.py": r"fontsize=\d|pad=\d{2}",
    "scripts/bandit_regret.py": r"fontsize=\d|pad=\d{2}",
    "scripts/brand/make_assets.py": r"(font-size|gap|margin|padding|max-width):\s*[1-9]",
    "scripts/demo/film.py": r"(font-size|gap|margin|padding|max-width|bottom|font):\s*[1-9]|Inter,",
}


@pytest.mark.parametrize("path", sorted(PY_LITERALS))
def test_no_size_or_spacing_literal_in_python(path: str):
    pat = re.compile(PY_LITERALS[path])
    bad = [f"{path}:{i}: {ln.strip()[:100]}" for i, ln in enumerate((ROOT / path).read_text().splitlines(), 1)
           if pat.search(ln) and not ln.lstrip().startswith("#")]
    assert not bad, "size / spacing literal outside ui/theme.py:\n" + "\n".join(bad)


def test_the_length_guard_catches_a_literal():
    assert LENGTH.search("a { padding: 14px 26px }") and not LENGTH.search("a { padding: var(--nr-space-2) }")


def test_new_token_scales_reach_css():
    v = theme.css_variables()
    for name in ("--nr-tracking-caps", "--nr-size-control", "--nr-size-icon-drop", "--nr-motion-rise",
                 "--nr-space-hair", "--nr-radius-xs", "--nr-border-top"):
        assert name + ":" in v, name
