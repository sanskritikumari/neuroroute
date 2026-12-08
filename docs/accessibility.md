# Accessibility

An audit of the dashboard against WCAG 2.1 AA:
- text contrast (1.4.3);
- focus visible (2.4.7);
- names for controls (4.1.2);
- text alternatives (1.1.1);
- use of colour (1.4.1).

Every failure was fixed **by changing which token is used**; the brand palette is unchanged.

**Result:** 30 distinct text/background pairs in the rendered UI. All
27 pairs of enabled text pass, as do the 24 pairs in the graph,
charts and video. There are 0 failures, 0 unnamed controls,
0 images without a text alternative, and every keyboard focus stop shows a visible ring
(0 without). The only pair below the minimum is the label of a *disabled* slider
(2.78:1, shown while the budget cap is off);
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

The first audit found 8 pairs below the minimum:

| text | background | size | ratio | needs | where | fix (token swap) |
|---|---|---|---|---|---|---|
| #F1E7D4 | #F1E7D4 | normal | 1.0 | 4.5 | `nr-num` | threshold label: its own `bg` background (it sat on the marker line in the DOM) |
| #DFC9A0 | #DFA651 | normal | 1.34 | 4.5 | `stSliderThumbValue` | slider values: their own `surface` background (they sat on the anzac thumb in the DOM) |
| #DFC9A0@0.85 | #9A461F | normal | 3.31 | 4.5 | `nr-why` | the *Why* toggle: no 85 % opacity (full text token; escalated text uses `text_strong`) |
| #3DD56D@0.60 | #241D39 | normal | 3.82 | 4.5 | `stCaptionContainer` | Streamlit captions: 60 % opacity → `text_muted` at full opacity; code in them → `accent` |
| #847571 | #1E1830 | normal | 3.88 | 4.5 | `nr-sig-name`, `nr-sig-val` | unused confidence signals: `text_faint` → `text_muted` (6.28:1) |
| #DFC9A0 | #9A461F | normal | 3.98 | 4.5 | `nr-badge.nr-st-escalated`, `nr-banner-path`, `nr-banner.nr-st-escalated` | the *Why* toggle: no 85 % opacity (full text token; escalated text uses `text_strong`) |
| #DFC9A0@0.60 | #2A2142 | normal | 4.3 | 4.5 | `stCaptionContainer` | Streamlit captions: 60 % opacity → `text_muted` at full opacity; code in them → `accent` |
| #AC9A86@0.85 | #2A2142 | normal | 4.41 | 4.5 | `nr-why` | the *Why* toggle: no 85 % opacity (full text token; escalated text uses `text_strong`) |

Two of these were measurement artefacts of the DOM: a label positioned over a thin marker line or a slider thumb,
while the eye sees the panel behind it. They were fixed anyway by giving the label its own background, so the label
is now right structurally too.

## Contrast table: rendered UI (after the fixes)

Colours with `@0.60` are drawn at that opacity, and the ratio accounts for it.

| text | background | size | ratio | needs | result | where | e.g. |
|---|---|---|---|---|---|---|---|
| #DFC9A0@0.40 | #1E1830 | normal | **2.78** | 4.5 | ⚪ exempt (disabled) | `stMarkdownContainer` | Max cost per query ($); Max latency per query (s) |
| #DFC9A0@0.60 | #1E1830 | normal | **4.62** | 4.5 | ✅ | `stFileUploaderDropzoneInstructions`, `stMetricDelta` | Limit 200MB per file; • PNG, JPG, JPEG, WEBP, BMP, TIF, TIFF |
| #F1E7D4 | #9A461F | normal | **5.24** | 4.5 | ✅ | `nr-badge.nr-st-escalated`, `nr-banner-path`, `nr-banner.nr-st-escalated` | small → RAG + medium; escalated |
| #F1E7D4 | #9A461F | large | **5.24** | 3.0 | ✅ | `nr-banner-body`, `nr-banner-title`, `nr-escbar.nr-st-escalated` | ESCALATED; The small model answered with confidence 0.24, below the 0.9 |
| #AC9A86 | #2A2142 | normal | **5.54** | 4.5 | ✅ | `nr-badge.nr-st-pending`, `nr-banner-body`, `nr-banner.nr-st-pending` | 6/7; Provider |
| #AC9A86 | #2A2142 | large | **5.54** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title` | PENDING banner; a path line |
| #AC9A86 | #1E1830 | normal | **6.28** | 4.5 | ✅ | `nr-answer`, `nr-card`, `nr-chip-help` | The cheapest path to a confident answer, escalating only whe; mock provider: answers, costs and latencies are simulated, n |
| #DFC9A0 | #2F4534 | normal | **6.43** | 4.5 | ✅ | `nr-badge.nr-st-cheap`, `nr-badge.nr-st-done`, `nr-badge.nr-st-reused` | small model; calculator → small |
| #DFC9A0 | #2F4534 | large | **6.43** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title`, `nr-num` | $0.0025; No escalation needed: answered on the first path |
| #DFC9A0 | #44345F | normal | **6.83** | 4.5 | ✅ | `nr-badge.nr-st-active`, `nr-badge.nr-st-notice`, `nr-banner-body` | RAG + medium; large model |
| #DFC9A0 | #44345F | large | **6.83** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title`, `nr-num` | BUDGET LIMITED (cap $0.0002 and 5 s); Not escalated |
| #DFC9A0 | #6B1B34 | normal | **7.1** | 4.5 | ✅ | `nr-badge.nr-st-contradicted`, `nr-badge.nr-st-high_risk`, `nr-badge.nr-st-review` | multi-model + verify; 2 models + verifier |
| #DFC9A0 | #6B1B34 | large | **7.1** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title` | HIGH RISK: ESCALATED UP FRONT; large model (skipped) → multi-model + verify |
| #DFA651 | #241D39 | normal | **7.41** | 4.5 | ✅ | `stCaptionContainer` | summary.csv; results |
| #FD971F | #1E1830 | normal | **7.83** | 4.5 | ✅ | `stJson` | ... |
| #1E1830 | #DFA651 | normal | **7.9** | 4.5 | ✅ | `nr-badge.nr-st-highlight`, `nr-badge.nr-st-simulated`, `nr-banner-body` | SIMULATED MODE; Route it ✦ |
| #DFA651 | #1E1830 | large | **7.9** | 3.0 | ✅ | `nr-ladder-arrow`, `nr-lead`, `stMarkdownContainer` | 🚀 Live Router; cheapest path that is still confident |
| #DFA651 | #1E1830 | normal | **7.9** | 4.5 | ✅ | `nr-excard-go`, `stMarkdownContainer` | 🧾 Receipt photo: try the image path; Run ▸ |
| #1E1830 | #DFA651 | large | **7.9** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title` | SIMULATED RESULTS; 20 of 20 logged runs are SIMULATED |
| #F1E7D4 | #44345F | normal | **9.0** | 4.5 | ✅ | `nr-table.nr-nodes` | Node; Model / engine |
| #DFC9A0 | #2A2142 | normal | **9.32** | 4.5 | ✅ | `nr-badge.nr-st-error`, `nr-banner-body`, `nr-banner.nr-st-error` | Mode; live |
| #DFC9A0 | #2A2142 | normal | **9.32** | 4.5 | ✅ | `stSliderThumbValue` | $0.002; 5.00 |
| #DFC9A0 | #2A2142 | large | **9.32** | 3.0 | ✅ | `nr-banner-path`, `nr-banner-title` | ERROR banner; a path line |
| #DFC9A0 | #1E1830 | large | **10.58** | 3.0 | ✅ | `nr-brand`, `stHeadingWithActionElements`, `stMarkdownContainer` | NeuroRoute; 📊 Benchmark |
| #DFC9A0 | #1E1830 | normal | **10.58** | 4.5 | ✅ | `nr-card`, `nr-claim`, `nr-claim-ev` | Your question; Image (optional) |
| #DFC9A0 | #1E1830 | normal | **10.58** | 4.5 | ✅ | `stSliderTickBarMax`, `stSliderTickBarMin` | $0.0001; $0.025 |
| #F1E7D4 | #2A2142 | large | **12.28** | 3.0 | ✅ | `nr-num` | $0.000076; 0.3 s |
| #F1E7D4 | #1E1830 | large | **13.94** | 3.0 | ✅ | `nr-answer`, `nr-card`, `nr-conf-v.nr-num` | Ask; NeuroRoute answers every question on the |
| #F1E7D4 | #1E1830 | normal | **13.94** | 4.5 | ✅ | `nr-card`, `nr-num`, `nr-sig-name` | What is the capital of Canada?; threshold 0.90 |
| #F9F8F5 | #1E1830 | normal | **16.1** | 4.5 | ✅ | `stJson` | {; } |

## Contrast table: execution graph, charts, demo video

Graph labels can be scaled below large-text size on narrow panels, so they are held to 4.5:1. Chart colours with
an alpha (`…B2`) are blended over the background first.

| surface | element | text | background | size | ratio | needs | result |
|---|---|---|---|---|---|---|---|
| graph | node label · pending | #AC9A86 | #2A2142 | normal | **5.54** | 4.5 | ✅ |
| graph | node label · running | #DFC9A0 | #44345F | normal | **6.83** | 4.5 | ✅ |
| graph | node label · done | #DFC9A0 | #2F4534 | normal | **6.43** | 4.5 | ✅ |
| graph | node label · escalated | #F1E7D4 | #9A461F | normal | **5.24** | 4.5 | ✅ |
| graph | node label · reused | #DFC9A0 | #2F4534 | normal | **6.43** | 4.5 | ✅ |
| graph | node label · error | #DFC9A0 | #2A2142 | normal | **9.32** | 4.5 | ✅ |
| graph | query / escalate / answer node · high_risk | #DFC9A0 | #6B1B34 | normal | **7.1** | 4.5 | ✅ |
| graph | query / escalate / answer node · highlight | #1E1830 | #DFA651 | normal | **7.9** | 4.5 | ✅ |
| graph | query / escalate / answer node · escalated | #F1E7D4 | #9A461F | normal | **5.24** | 4.5 | ✅ |
| graph | query / escalate / answer node · review | #DFC9A0 | #6B1B34 | normal | **7.1** | 4.5 | ✅ |
| graph | query / escalate / answer node · done | #DFC9A0 | #2F4534 | normal | **6.43** | 4.5 | ✅ |
| graph | answer node · not confident | #F1E7D4 | #2A2142 | normal | **12.28** | 4.5 | ✅ |
| graph | step cluster label, edge label | #DFC9A0 | #1E1830 | normal | **10.58** | 4.5 | ✅ |
| graph | SIMULATED graph label | #DFA651 | #1E1830 | normal | **7.9** | 4.5 | ✅ |
| charts | titles, labels, values | #DFC9A0 | #1E1830 | normal | **10.58** | 4.5 | ✅ |
| charts | axis labels, tick labels, notes | #DFC9A0B2 | #1E1830 | normal | **5.81** | 4.5 | ✅ |
| charts | label inside the target zone | #DFC9A0 | #273132 | normal | **8.27** | 4.5 | ✅ |
| charts | SIMULATED badge | #1E1830 | #DFA651 | large | **7.9** | 3.0 | ✅ |
| video | title, commands | #F1E7D4 | #1E1830 | large | **13.94** | 3.0 | ✅ |
| video | tagline, footnote | #AC9A86 | #1E1830 | normal | **6.28** | 4.5 | ✅ |
| video | make api / docker (accent) | #DFA651 | #1E1830 | normal | **7.9** | 4.5 | ✅ |
| video | commands box | #F1E7D4 | #2A2142 | normal | **12.28** | 4.5 | ✅ |
| video | SIMULATED demo badge | #1E1830 | #DFA651 | large | **7.9** | 3.0 | ✅ |
| video | caption bar | #F1E7D4 | #2A2142 | large | **12.28** | 3.0 | ✅ |

All pass.

Data marks in the charts (not text) are checked separately by the palette validator: each series colour is
≥ 3:1 against the chart background, colour-blind ΔE ≥ 9.3 (see [design_system.md](design_system.md#charts)).

## Focus states

A 3 px **anzac** ring (7.9:1 against the page), offset by 2 px, appears on every focusable element:
- buttons, links, tabs, sliders, inputs, toggles and checkboxes;
- select boxes, the uploader, expanders and the *Why* toggles;
- the main scroll region, as an inset ring.

The offset means the ring also shows around the anzac primary button. The example cards show the ring around the
whole card when their (transparent) button has focus.

Keyboard check: **42 focus stops, 0 without a visible ring,
0 without a name.**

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
