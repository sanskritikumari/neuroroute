"""README and brand assets, all into docs/assets/ with one naming scheme (neuroroute-<what>[-<size>].<ext>).

    python scripts/brand/make_assets.py brand                  # logo + favicon (SVG, PNG, ICO) and the hero banner
    python scripts/brand/make_assets.py shots --url URL        # landing + 3 screenshots + the live-router GIF, from the app
    python scripts/brand/make_assets.py all --url URL

Start the app for "shots" in mock mode with a fresh semantic cache, e.g.
    LLM_PROVIDER=mock SEMANTIC_CACHE_PATH=/tmp/sc.sqlite streamlit run app.py --server.port 8610
Needs playwright (+ chromium) and ffmpeg (for the GIF).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "assets"

FILES = {   # the asset set: one place for every name
    "logo_svg": "neuroroute-logo.svg", "logo_png": "neuroroute-logo-512.png",
    "favicon_svg": "neuroroute-favicon.svg", "favicon_32": "neuroroute-favicon-32.png",
    "favicon_180": "neuroroute-favicon-180.png", "favicon_ico": "neuroroute-favicon.ico",
    "hero": "neuroroute-hero.png", "landing": "neuroroute-screenshot-landing.png",
    "easy": "neuroroute-screenshot-easy.png",
    "escalation": "neuroroute-screenshot-escalation.png", "review": "neuroroute-screenshot-review.png",
    "gif": "neuroroute-live-router.gif",
}


def _render(html: str, path: Path, width: int, height: int, transparent: bool = False) -> None:
    """Render an HTML page to a PNG with headless Chromium."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        page_file = Path(tmp) / "page.html"
        page_file.write_text(html, encoding="utf-8")
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": width, "height": height})
        pg.goto(page_file.as_uri())
        pg.wait_for_timeout(1200)                         # web fonts
        pg.screenshot(path=str(path), omit_background=transparent)
        b.close()


HERO_W, HERO_H = 1600, 520          # the banner canvas, in px


def hero_html() -> str:
    """The README hero banner: the mark, the name, the one-line promise and the escalation ladder."""
    from ui import theme
    from ui.brand import logo_svg
    from ui.view import TIER_LABEL, badge

    rungs = '<span class="arr">→</span>'.join(
        f'<span class="rung">{badge(st, TIER_LABEL[t])}<span class="cost">{c}</span></span>'
        for t, st, c in [("small", "cheap", "$"), ("rag_medium", "active", "$$"), ("large", "active", "$$$"),
                         ("multi_verify", "high_risk", "$$$$")])
    c, F, D = theme.COLOR, theme.DISPLAY_FONT, theme.DISPLAY_SPACE
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{theme.css()}
html, body {{ margin: 0; width: {HERO_W}px; height: {HERO_H}px; overflow: hidden; }}
body {{ background: radial-gradient(75% 100% at 18% 30%, {theme.mix(theme.P['blackcurrant'], c['bg'], 0.35)},
        {c['bg']} 70%); font-family: var(--nr-family-sans); color: {c['text']};
        display: flex; align-items: center; gap: var(--nr-space-6); padding: 0 {D['gutter']}; box-sizing: border-box; }}
body > svg {{ flex: none; filter: drop-shadow({theme.SHADOW['lg']}); }}
.name {{ font-size: {F['6xl']}; font-weight: var(--nr-weight-heavy); letter-spacing: var(--nr-tracking-tight);
         color: {c['text_strong']}; line-height: 1; }}
.tag {{ font-size: {F['2xl']}; color: {c['text']}; margin: var(--nr-space-2) 0 var(--nr-space-4); line-height: 1.25;
        max-width: {D['tag_max']}; }}
.tag b {{ color: {c['accent']}; }}
.ladder {{ display: flex; align-items: center; gap: var(--nr-space-1); }}
.rung {{ display: inline-flex; align-items: center; gap: var(--nr-space-1); }}
.rung .nr-badge {{ font-size: {F['sm']}; padding: var(--nr-space-half) var(--nr-space-2); }}
.cost {{ font-family: var(--nr-family-mono); font-size: {F['sm']}; color: {c['text_muted']}; }}
.arr {{ color: {c['accent']}; font-size: {F['xl']}; font-weight: var(--nr-weight-heavy); }}
</style></head><body>{logo_svg(theme.px(D['hero_logo']))}<div><div class="name">NeuroRoute</div>
<div class="tag">The <b>cheapest path to a confident answer</b>, escalating only when it has to.</div>
<div class="ladder">{rungs}</div></div></body></html>"""


def make_brand() -> list[Path]:
    """Logo, favicon (SVG / PNG / ICO) and the hero banner."""
    from PIL import Image

    from ui.brand import favicon_svg, logo_svg

    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    (OUT / FILES["logo_svg"]).write_text(logo_svg(512), encoding="utf-8")
    (OUT / FILES["favicon_svg"]).write_text(favicon_svg(64), encoding="utf-8")
    made += [OUT / FILES["logo_svg"], OUT / FILES["favicon_svg"]]
    page = '<html><body style="margin:0;background:transparent">{}</body></html>'
    _render(page.format(logo_svg(512)), OUT / FILES["logo_png"], 512, 512, transparent=True)
    for size, key in ((32, "favicon_32"), (180, "favicon_180")):
        _render(page.format(favicon_svg(size)), OUT / FILES[key], size, size, transparent=True)
    with tempfile.TemporaryDirectory() as tmp:
        big = Path(tmp) / "fav256.png"
        _render(page.format(favicon_svg(256)), big, 256, 256, transparent=True)
        Image.open(big).save(OUT / FILES["favicon_ico"], sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    _render(hero_html(), OUT / FILES["hero"], HERO_W, HERO_H)
    made += [OUT / FILES[k] for k in ("logo_png", "favicon_32", "favicon_180", "favicon_ico", "hero")]
    return made


def _idle(pg: "object") -> None:
    """Wait for the Streamlit script to finish its run."""
    time.sleep(0.8)
    pg.wait_for_function("document.querySelector('.stApp')?.getAttribute('data-test-script-state') !== 'running'",
                         timeout=90000)
    pg.mouse.move(4, 4)
    time.sleep(1.8)


def make_shots(url: str) -> list[Path]:
    """Three screenshots (easy path, escalation, human review) and the live-router GIF, from a running app."""
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 900
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": W, "height": H})
        pg.goto(url)
        pg.wait_for_selector("text=cheapest path that is still confident", timeout=90000)
        time.sleep(2.5)
        pg.screenshot(path=str(OUT / FILES["landing"]))

        def routed() -> None:
            if pg.get_by_text("from the semantic cache").count():
                raise SystemExit("the semantic cache answered: restart the app with a fresh SEMANTIC_CACHE_PATH")

        def scroll_to(selector: str, offset: int) -> None:
            pg.evaluate("""([sel, off]) => { const e = document.querySelector(sel);
              const m = document.querySelector('[data-testid="stMain"]');
              m.scrollTo({top: e.getBoundingClientRect().top + m.scrollTop - off}); }""", [selector, offset])
            time.sleep(0.8)

        pg.get_by_role("button", name="⚡ Easy fact").first.click()
        _idle(pg)
        routed()
        pg.screenshot(path=str(OUT / FILES["easy"]))
        pg.get_by_role("button", name="🪜 Forced escalation").first.click()
        _idle(pg)
        routed()
        scroll_to(".nr-banner.nr-st-escalated", 110)             # the ESCALATED banner, the comparison and the graph
        pg.screenshot(path=str(OUT / FILES["escalation"]))
        scroll_to(".nr-header", 40)
        # human review: a high-risk question under a $0.0005 cap: it can't afford the verified top tier, and the
        # best answer the cap allows is below the bar, so it goes to a person
        pg.get_by_role("textbox", name="Your question").fill("What is the maximum daily dose of Zorvatin for adults?")
        pg.keyboard.press("Control+Enter")
        _idle(pg)
        pg.get_by_text("Cap the budget").click()
        _idle(pg)
        thumb = pg.locator('[role="slider"][aria-valuetext^="$"]').first        # the cost cap, not the sidebar's
        thumb.focus()
        for key in ["ArrowLeft"] * 10 + ["ArrowRight"] * 2:      # to the lowest step, then up to $0.0005
            pg.keyboard.press(key)
            time.sleep(0.05)
        _idle(pg)
        if thumb.get_attribute("aria-valuetext") != "$0.0005":
            raise SystemExit(f"the cost cap is {thumb.get_attribute('aria-valuetext')}, not $0.0005")
        pg.get_by_role("button", name="Route it ✦").click()
        _idle(pg)
        if not pg.get_by_text("NEEDS HUMAN REVIEW").count():
            raise SystemExit("the human-review case did not trigger: check the cap ($0.0005) and the tuned config")
        pg.screenshot(path=str(OUT / FILES["review"]))
        b.close()

        # the GIF: a fresh session, one card, the stages and the graph filling in
        with tempfile.TemporaryDirectory() as tmp:
            ctx = b2 = None
            b2 = p.chromium.launch()
            ctx = b2.new_context(viewport={"width": W, "height": H}, record_video_dir=tmp,
                                 record_video_size={"width": W, "height": H})
            pg = ctx.new_page()
            t0 = time.monotonic()
            pg.goto(url)
            pg.wait_for_selector("text=cheapest path that is still confident", timeout=90000)
            time.sleep(1.5)
            start = time.monotonic() - t0
            pg.get_by_role("button", name="💊 Risky medical").first.click()
            _idle(pg)
            time.sleep(2.0)
            end = time.monotonic() - t0
            ctx.close()
            b2.close()
            raw = next(Path(tmp).glob("*.webm"))
            gif = OUT / FILES["gif"]
            vf = "fps=10,scale=960:-1:flags=lanczos"
            pal = Path(tmp) / "pal.png"
            ss, dur = f"{max(0.0, start - 0.3):.2f}", f"{end - start + 0.3:.2f}"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", ss, "-t", dur, "-i", str(raw), "-vf",
                            f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", ss, "-t", dur, "-i", str(raw), "-i", str(pal),
                            "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                            "-loop", "0", str(gif)], check=True)
    return [OUT / FILES[k] for k in ("landing", "easy", "escalation", "review", "gif")]


def main(argv: "list | None" = None) -> int:
    """Make the brand assets, the app screenshots, or both."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("brand", "shots", "all"))
    ap.add_argument("--url", default="http://localhost:8501")
    a = ap.parse_args(argv)
    made = []
    if a.what in ("brand", "all"):
        made += make_brand()
    if a.what in ("shots", "all"):
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg is needed for the GIF")
        made += make_shots(a.url)
    for m in made:
        print("wrote", m.relative_to(ROOT), f"{m.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
