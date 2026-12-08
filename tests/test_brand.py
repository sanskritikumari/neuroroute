"""The logo, favicon and README assets: drawn from the palette, named consistently, and wired into the app and the
README."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.brand.make_assets import FILES
from ui import theme
from ui.brand import favicon_svg, header_mark, logo_svg

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"


def test_mark_is_valid_svg_in_palette_colours():
    allowed = {c.upper() for c in (theme.P["anzac"], theme.P["blackcurrant"], theme.P["near_black"],
                                   theme.mix(theme.P["anzac"], theme.P["blackcurrant"], 0.35))}
    for svg in (logo_svg(), logo_svg(tile=False), favicon_svg()):
        ET.fromstring(svg)                                                  # well-formed
        used = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}", svg)}
        assert used and used <= allowed, used - allowed
    assert theme.P["anzac"] in favicon_svg() and theme.P["blackcurrant"] in favicon_svg()
    assert 'aria-hidden="true"' in header_mark() and "<title>" not in header_mark()   # decorative beside the name
    assert 'role="img" aria-label="NeuroRoute"' in logo_svg()


def test_every_asset_exists_with_the_naming_scheme():
    for key, name in FILES.items():
        assert re.fullmatch(r"neuroroute-[a-z0-9-]+\.(svg|png|ico|gif)", name), name
        assert (ASSETS / name).exists() and (ASSETS / name).stat().st_size > 0, name
    from PIL import Image

    assert Image.open(ASSETS / FILES["hero"]).size == (1600, 520)
    assert Image.open(ASSETS / FILES["favicon_32"]).size == (32, 32)
    gif = Image.open(ASSETS / FILES["gif"])
    assert getattr(gif, "n_frames", 1) > 20                                  # animated


def test_app_uses_the_logo_and_favicon():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'neuroroute-favicon-32.png' in src and "page_icon=str(_FAVICON)" in src
    assert 'header_mark(theme.px(theme.SIZE["logo"]))' in src


def test_readme_shows_the_assets_and_every_image_exists():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key in ("logo_svg", "gif"):                  # the logo in the title, the live-router GIF under the headline
        assert f"docs/assets/{FILES[key]}" in readme, key
    for src in re.findall(r'<img src="([^"]+)"', readme) + re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        if not src.startswith("http"):
            assert (ROOT / src).exists(), src
    for alt in re.findall(r'<img src="docs/assets/neuroroute-(?:screenshot|live|hero)[^"]*" alt="([^"]*)"', readme):
        assert len(alt) > 40                                                   # screenshots described


def test_make_docs_keeps_the_hero_above_the_claim(monkeypatch):
    import scripts.make_docs as md

    monkeypatch.setattr(md, "headline_claim", lambda f: "100% of fixed-pipeline accuracy at 50% of the cost")
    monkeypatch.setattr(md, "claim_note", lambda f: "note")
    txt = "<!-- hero:start -->\nBANNER\n<!-- hero:end -->\n\n# NeuroRoute\n"
    out = md.put_claim_first(txt, {})
    assert out.startswith("<!-- hero:start -->\nBANNER\n<!-- hero:end -->\n\n**100% of fixed-pipeline")
    assert md.put_claim_first(out, {}) == out                                   # idempotent
