"""Film the NeuroRoute dashboard for docs/media/demo.mp4 and demo.gif (see docs/media/README.md).

    python scripts/demo/film.py stills     # screenshots of the busiest moments, to check before recording
    python scripts/demo/film.py record     # the screencast (Playwright), with captions shown on the page

Expects the dashboard on http://localhost:8601 in mock mode with an EMPTY semantic cache (scripts/demo/make_demo.sh
starts one). Writes to $DEMO_DIR (default /tmp/neuroroute-demo): frames/*.jpg, raw/*.webm, marks_<mode>.json.
"""
import json
import sys
import time

from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui.theme import (BORDER, COLOR, DISPLAY_FONT as F, DISPLAY_SPACE as D, FONT_FAMILY, FONT_WEIGHT, RADIUS,  # noqa: E402
                      SHADOW, SPACE, STATES, TRACKING, rgba)       # every colour, size and gap from ui/theme.py

if TYPE_CHECKING:
    from playwright.sync_api import Page

URL = "http://localhost:8601"
W, H = 1600, 900
MODE = sys.argv[1] if len(sys.argv) > 1 else "stills"
import os

OUT = os.environ.get("DEMO_DIR", "/tmp/neuroroute-demo")
os.makedirs(f"{OUT}/frames", exist_ok=True)

# the caption bar and the title / closing cards, in the dashboard's theme
CAPTION_BG, CAPTION_FG = rgba(COLOR["surface"], 0.96), COLOR["text_strong"]
CAPTION_BORDER, CAPTION_SHADOW = COLOR["accent"], SHADOW["lg"]

CAPTION_STYLE = {"position": "fixed", "left": "50%", "bottom": SPACE["4"], "transform": "translateX(-50%)",
                 "zIndex": "999999", "background": CAPTION_BG, "color": CAPTION_FG,
                 "fontFamily": FONT_FAMILY["sans"], "fontWeight": FONT_WEIGHT["medium"], "fontSize": F["lg"],
                 "lineHeight": "1.3", "padding": f'{SPACE["2"]} {SPACE["3"]}', "borderRadius": RADIUS["lg"],
                 "maxWidth": D["card_max"], "textAlign": "center", "border": f'{BORDER["md"]} solid {CAPTION_BORDER}',
                 "boxShadow": CAPTION_SHADOW, "transition": "opacity .35s"}

CAPTION_JS = """(t) => {
  let el = document.getElementById('nr-cap');
  if (!el) {
    el = document.createElement('div'); el.id = 'nr-cap';
    Object.assign(el.style, """ + json.dumps(CAPTION_STYLE) + """);
    document.body.appendChild(el);
  }
  if (!t) { el.style.opacity = 0; return; }
  el.innerHTML = t; el.style.opacity = 1;
}"""

SCROLL_JS = """([sel, off]) => {
  const target = typeof sel === 'number' ? null :
    [...document.querySelectorAll(sel)].find(e => e.offsetParent !== null && e.getBoundingClientRect().height > 0);
  const main = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main') ||
               document.scrollingElement;
  const top = target ? target.getBoundingClientRect().top + main.scrollTop - off : sel;
  main.scrollTo({top: Math.max(0, top), behavior: 'smooth'});
}"""

CARD = (f'<html><body style="margin:0;background:{COLOR["bg"]};font-family:{FONT_FAMILY["sans"]};'
        f'color:{COLOR["text"]};display:flex;align-items:center;justify-content:center;height:100vh">'
        f'<div style="text-align:center;max-width:{D["card_max"]}">{{body}}</div></body></html>')
_B = BORDER["md"]

TITLE = CARD.replace("{body}", f"""<div style="font-size:{F['5xl']};font-weight:{FONT_WEIGHT['heavy']};letter-spacing:{TRACKING['snug']};color:{COLOR['text_strong']}">
<span style="color:{COLOR['accent']}">✦</span> NeuroRoute</div>
<div style="font-size:{F['3xl']};margin-top:{SPACE['2']};color:{COLOR['text_muted']}">The cheapest path to a confident answer,<br>escalating only when it has to</div>
<div style="display:inline-block;margin-top:{SPACE['5']};background:{STATES['simulated']['fill']};color:{STATES['simulated']['text']};
font-weight:{FONT_WEIGHT['bold']};font-size:{F['md']};padding:{SPACE['1']} {SPACE['3']};border-radius:{RADIUS['md']};border:{_B} solid {STATES['simulated']['border']}">
{STATES['simulated']['glyph']} SIMULATED demo: mock models, no API calls</div>""")

END = CARD.replace("{body}", f"""<div style="font-size:{F['4xl']};font-weight:{FONT_WEIGHT['heavy']};color:{COLOR['text_strong']}">Run it in 3 commands</div>
<pre style="text-align:left;font-family:{FONT_FAMILY['mono']};font-weight:500;font-size:{F['xl']};line-height:1.7;background:{COLOR['surface']};color:{COLOR['text_strong']};
padding:{SPACE['3']} {SPACE['5']};border-radius:{RADIUS['lg']};margin-top:{SPACE['4']};border:{_B} solid {COLOR['border']}">git clone https://github.com/sanskritikumari/neuroroute.git && cd neuroroute
make install
make app</pre>
<div style="font-size:{F['lg']};color:{COLOR['text_muted']};margin-top:{SPACE['3']}">API: <b style="color:{COLOR['accent']}">make api</b> · Docker: <b style="color:{COLOR['accent']}">docker compose up --build</b> · MIT licence</div>""")

marks = []
t0 = None


def mark(name: str) -> None:
    """Note when a scene starts (seconds since the page opened)."""
    marks.append({"scene": name, "t": round(time.monotonic() - t0, 2)})


def cap(page: "Page", text: str) -> None:
    """Show (or, with '', hide) the caption bar on the page."""
    page.evaluate(CAPTION_JS, text)


def scroll(page: "Page", sel: "str | int", wait: float = 1.6, off: int = 110) -> None:
    """Smooth-scroll the dashboard to the first visible element matching ``sel`` (or to a pixel offset)."""
    page.evaluate(SCROLL_JS, [sel, off])
    page.wait_for_timeout(int(wait * 1000))


def wait_idle(page: "Page", extra: float = 0.6) -> None:
    """Wait until Streamlit has finished running, then ``extra`` seconds."""
    page.wait_for_function("() => document.querySelector('.stApp')?.getAttribute('data-test-script-state') "
                           "!== 'running'", timeout=60000)
    page.wait_for_timeout(int(extra * 1000))


def still(page: "Page", name: str) -> None:
    """In stills mode, save a JPEG of the current screen."""
    if MODE == "stills":
        page.screenshot(path=f"{OUT}/frames/{name}.jpg", type="jpeg", quality=92)


def click_example(page: "Page", label: str) -> None:
    """Click one of the dashboard's example buttons and wait for the run."""
    page.get_by_role("button", name=label).click()
    page.wait_for_timeout(400)
    wait_idle(page)


def main() -> None:
    """Run the scripted session (stills or record) and save the scene marks."""
    global t0
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        kw = dict(viewport={"width": W, "height": H})
        if MODE == "record":
            kw.update(record_video_dir=f"{OUT}/raw", record_video_size={"width": W, "height": H})
        ctx = b.new_context(**kw)
        page = ctx.new_page()
        t0 = time.monotonic()
        page.set_content(TITLE)
        mark("title")
        page.wait_for_timeout(3500)
        mark("load")
        page.goto(URL)
        page.wait_for_selector("text=cheapest path that is still confident", timeout=60000)
        wait_idle(page, 1.0)                  # a fresh session: the landing view

        mark("landing")
        cap(page, "One sentence, one ladder, six cards: each card is a routing path, <b>tagged with where it goes</b>")
        still(page, "landing")
        page.wait_for_timeout(4200)

        mark("simple")
        cap(page, "<b>Forced escalation</b>: the small model can't answer confidently, so it climbs one rung")
        page.wait_for_timeout(1500)
        click_example(page, "🪜 Forced escalation")
        scroll(page, ".nr-answer")
        page.wait_for_timeout(1500)
        scroll(page, 'h3', 1.2)
        still(page, "simple_graph")
        page.wait_for_timeout(2200)

        mark("docs")
        scroll(page, 0, 1.0)
        cap(page, "A question about the company's documents: <b>retrieval</b> feeds the model")
        page.wait_for_timeout(1400)
        click_example(page, "📄 Company docs")
        scroll(page, ".nr-answer")
        page.wait_for_timeout(1800)
        cap(page, "Each claim in the answer is checked against the retrieved documents")
        scroll(page, ".nr-claims", 1.6, off=190)
        still(page, "docs_claims")
        page.wait_for_timeout(2600)

        mark("medical")
        scroll(page, 0, 1.0)
        cap(page, "A drug dose is <b>high risk</b>: two models and a verifier, straight away")
        page.wait_for_timeout(1400)
        click_example(page, "💊 Risky medical")
        scroll(page, ".nr-answer")
        page.wait_for_timeout(2400)
        scroll(page, "h3", 1.4)
        still(page, "medical_graph")
        page.wait_for_timeout(2400)

        mark("budget")
        scroll(page, 0, 1.0)
        cap(page, "A <b>$0.0002 cap</b>: the escalation it would make doesn't fit, so it stops and says so")
        page.wait_for_timeout(1400)
        click_example(page, "💰 Budget-limited")
        page.wait_for_timeout(1600)
        cap(page, "The label under the sliders shows, live, <b>how the cap changes the route</b>")
        page.evaluate("document.querySelector('.nr-route').scrollIntoView({block: 'center', behavior: 'smooth'})")
        page.wait_for_timeout(1400)
        still(page, "budget")
        page.wait_for_timeout(2600)

        mark("cache")
        scroll(page, 0, 1.0)
        cap(page, "Ask the escalation question again: the <b>semantic cache</b> answers it for $0, no model call")
        page.wait_for_timeout(1400)
        click_example(page, "🪜 Forced escalation")
        scroll(page, ".nr-banner.nr-st-saved")
        still(page, "cache")
        page.wait_for_timeout(2600)

        mark("meter")
        scroll(page, 0, 1.2)
        cap(page, "The meter keeps the running total saved against always calling the large model")
        still(page, "meter")
        page.wait_for_timeout(3000)

        mark("bench")
        cap(page, "Benchmark: rule-based router vs a <b>learned router</b>, on held-out questions")
        page.get_by_role("tab", name="Benchmark").click()
        wait_idle(page, 1.5)
        page.get_by_role("tab", name="Cost vs accuracy").click()
        page.wait_for_timeout(800)
        scroll(page, '[data-testid="stImage"]', 1.6, off=60)
        still(page, "pareto")
        page.wait_for_timeout(3600)

        mark("bandit")
        cap(page, "A contextual bandit learns, online, which path to start on")
        page.get_by_role("tab", name="Bandit regret").click()
        page.wait_for_timeout(800)
        scroll(page, '[data-testid="stImage"]', 1.4, off=60)
        still(page, "bandit")
        page.wait_for_timeout(3400)

        mark("end")
        cap(page, "")
        page.set_content(END)
        still(page, "end")
        page.wait_for_timeout(10000)          # the screencast lags and drops its last seconds on close
        mark("stop")
        ctx.close()
        b.close()
    json.dump(marks, open(f"{OUT}/marks_{MODE}.json", "w"), indent=1)
    print(marks)


if __name__ == "__main__":
    main()
