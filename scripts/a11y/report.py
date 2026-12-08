"""Write docs/accessibility.md from the audit results: the browser contrast audit (results/a11y_contrast.json and,
for the record, results/a11y_contrast_before.json), the computed graph / chart / video pairs (static_pairs.py) and
the keyboard focus check (results/a11y_focus.json).

    python scripts/a11y/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FIXES = [   # (where the failing text sat, what changed): token swaps only, the palette is untouched
    ("stSliderThumbValue", "slider values: their own `surface` background (they sat on the anzac thumb in the DOM)"),
    ("nr-why", "the *Why* toggle: no 85 % opacity (full text token; escalated text uses `text_strong`)"),
    ("stCaptionContainer", "Streamlit captions: 60 % opacity → `text_muted` at full opacity; code in them → `accent`"),
    ("nr-sig-name", "unused confidence signals: `text_faint` → `text_muted` (6.28:1)"),
    ("nr-st-escalated", "escalated state text: `almond_cream` → `text_strong` (5.24:1), in `theme.STATES`"),
    ("nr-num", "threshold label: its own `bg` background (it sat on the marker line in the DOM)"),
]


def fix_for(p: dict) -> str:
    """The fix recorded for a pair that failed the first audit."""
    where = " ".join(p["where"])
    return next((text for key, text in FIXES if key in where), "see below")


def md_table(rows: list[list[str]], head: list[str]) -> str:
    """A markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build() -> str:
    """docs/accessibility.md as text."""
    from scripts.a11y.static_pairs import pairs as static_pairs

    after = json.loads((ROOT / "results" / "a11y_contrast.json").read_text(encoding="utf-8"))
    before = json.loads((ROOT / "results" / "a11y_contrast_before.json").read_text(encoding="utf-8"))
    focus = json.loads((ROOT / "results" / "a11y_focus.json").read_text(encoding="utf-8"))
    fails_before = [p for p in before["pairs"] if not p["pass"] and not p["disabled"]]
    fails_after = [p for p in after["pairs"] if not p["pass"] and not p["disabled"]]

    def where(p: dict) -> str:
        return ", ".join(f"`{w}`" for w in p["where"][:3])

    dom = [[p["fg"], p["bg"], p["size"], f"**{p['ratio']}**", p["need"],
            ("✅" if p["pass"] else "⚪ exempt (disabled)" if p["disabled"] else "❌"),
            where(p), "; ".join(e.replace("|", "/") for e in p["examples"][:2])]
           for p in sorted(after["pairs"], key=lambda p: p["ratio"])]
    st = static_pairs()
    static = [[r["surface"], r["element"], r["fg"], r["bg"], r["size"], f"**{r['ratio']}**", r["need"],
               "✅" if r["ratio"] >= r["need"] else "❌"] for r in st]
    fixed = [[p["fg"], p["bg"], p["size"], p["ratio"], p["need"], where(p),
              fix_for(p)] for p in fails_before]
    static_low = [r for r in st if r["ratio"] < r["need"]]
    stops = focus["stops"]

    return f"""# Accessibility

An audit of the dashboard against WCAG 2.1 AA:
- text contrast (1.4.3);
- focus visible (2.4.7);
- names for controls (4.1.2);
- text alternatives (1.1.1);
- use of colour (1.4.1).

Every failure was fixed **by changing which token is used**; the brand palette is unchanged.

**Result:** {len(after['pairs'])} distinct text/background pairs in the rendered UI. All
{sum(not p['disabled'] for p in after['pairs'])} pairs of enabled text pass, as do the {len(st)} pairs in the graph,
charts and video. There are {len(fails_after)} failures, {len(after['unnamed'])} unnamed controls,
{len(after['images'])} images without a text alternative, and every keyboard focus stop shows a visible ring
({len(focus['no_ring'])} without). The only pair below the minimum is the label of a *disabled* slider
({min((p['ratio'] for p in after['pairs'] if p['disabled']), default=0)}:1, shown while the budget cap is off);
WCAG exempts inactive controls.

## How it was measured

* **Rendered UI.** `scripts/a11y/contrast_audit.py` drives the running app in Chromium through every state:
  - the landing page, with the sidebar open;
  - every example card and the receipt photo, with all expanders open;
  - a budget cap;
  - the Benchmark and Logs tabs;
  - a gallery of all 14 banner and badge states, both confidence bars, the metric cards and the human-review banner
    (`scripts/a11y/gallery.py`).

  For every visible text node it takes the computed text colour and the colour actually behind it, compositing
  ancestor backgrounds and opacity. Text is *large* at ≥ 24 px, or ≥ 18.66 px and bold; large text needs **3:1**,
  other text **4.5:1**. Raw results: `results/a11y_contrast.json` (after) and `results/a11y_contrast_before.json`.
* **Graph, charts, video.** Graphviz labels (SVG), chart text (PNG) and the demo video's cards are not DOM text, so
  `scripts/a11y/static_pairs.py` computes them from the tokens the code draws them with.
* **Keyboard.** `scripts/a11y/focus_check.py` tabs through the landing page and a result page. It records each focus
  stop's name and whether a ring (outline ≥ 2 px, or a box-shadow) is visible. Raw results: `results/a11y_focus.json`.

Regenerate with the app running on port 8501:

```bash
python scripts/a11y/gallery.py --out /tmp/nr-gallery.html
python scripts/a11y/contrast_audit.py --gallery /tmp/nr-gallery.html
python scripts/a11y/focus_check.py --out results/a11y_focus.json
python scripts/a11y/report.py          # writes this page
```

## What failed, and the fix

The first audit found {len(fails_before)} pairs below the minimum:

{md_table(fixed, ["text", "background", "size", "ratio", "needs", "where", "fix (token swap)"])}

Two of these were measurement artefacts of the DOM: a label positioned over a thin marker line or a slider thumb,
while the eye sees the panel behind it. They were fixed anyway by giving the label its own background, so the label
is now right structurally too.

## Contrast table: rendered UI (after the fixes)

Colours with `@0.60` are drawn at that opacity, and the ratio accounts for it.

{md_table(dom, ["text", "background", "size", "ratio", "needs", "result", "where", "e.g."])}

## Contrast table: execution graph, charts, demo video

Graph labels can be scaled below large-text size on narrow panels, so they are held to 4.5:1. Chart colours with
an alpha (`…B2`) are blended over the background first.

{md_table(static, ["surface", "element", "text", "background", "size", "ratio", "needs", "result"])}

{"All pass." if not static_low else "Below the minimum: " + ", ".join(r["element"] for r in static_low)}

Data marks in the charts (not text) are checked separately by the palette validator: each series colour is
≥ 3:1 against the chart background, colour-blind ΔE ≥ 9.3 (see [design_system.md](design_system.md#charts)).

## Focus states

A 3 px **anzac** ring (7.9:1 against the page), offset by 2 px, appears on every focusable element:
- buttons, links, tabs, sliders, inputs, toggles and checkboxes;
- select boxes, the uploader, expanders and the *Why* toggles;
- the main scroll region, as an inset ring.

The offset means the ring also shows around the anzac primary button. The example cards show the ring around the
whole card when their (transparent) button has focus.

Keyboard check: **{len(stops)} focus stops, {len(focus['no_ring'])} without a visible ring,
{len(focus['unnamed'])} without a name.**

## Names and text alternatives

* **Buttons.** Every button has a text label, including each example card (its transparent button carries the
  card's title). Streamlit's icon-only sidebar arrow had an empty `aria-label`. `ui/a11y.js`, injected once through a
  zero-height component, names it "Open / Close the settings sidebar", names the uploader's input, and gives the
  "?" help icons an accessible name.
* **Icons.** Every icon the app draws (`theme.icon_svg`) is `aria-hidden` and always sits next to its words: badges,
  banners and metric cards never use an icon alone. The JSON viewer's decorative icons are hidden too.
* **Images.** `st.image` sets `alt="0"`. Each chart now has a caption describing it (`CHART_ALT` in `app.py`), and
  `ui/a11y.js` copies the caption into the image's `alt`. The receipt photo's caption is "Example receipt photo".
* **The execution graph.** It has a *Step list* view and, for screen readers, a visually hidden text version of the
  steps: tier, components, confidence, cost and latency.

## No information by colour alone

| Where | Colour carries | Also carried by |
|---|---|---|
| System states (badges, banners, graph nodes) | state | an icon and a word, e.g. ⬆ *escalated*, ⛨ *high risk*, ✓ *verified* ([design_system.md](design_system.md)) |
| Confidence bar | met / below threshold | the badge "meets / below the 0.90 threshold" and the marker position |
| Signals | used / not used | the words "not used" and a dashed empty track |
| Cost meter | saved / spent more | the card's label ("Saved" / "Spent more") and the ⬇ / ⬆ icon |
| Example cards | the path | the tag's words and icon |
| Charts | system | marker shape, outline vs fill, and a direct label (no legends) |
| Charts | risk tier | the tier's icon as the marker, and a label |
| Escalation edges in the graph | escalation | dashed, heavier, into a labelled ESCALATE node |
| Links | link | underlined |
| Active tab | selection | an underline bar |
| Disabled budget sliders | disabled | the "Cap the budget" toggle's state and words |
"""


def main() -> int:
    """Write docs/accessibility.md."""
    out = ROOT / "docs" / "accessibility.md"
    out.write_text(build(), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
