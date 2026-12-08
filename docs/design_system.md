# Design system: system states

NeuroRoute shows the same handful of situations everywhere: a query took the cheap path, a step is running,
the router escalated, a query is high risk, an answer was verified. Each situation is a **state**, and each state
has exactly one colour, one icon and one text label. The dashboard, the execution graph, the charts and the README
media all draw a state the same way.

**Meaning never depends on colour alone.** Every place that shows a state also shows its icon and its words. If you
print a screenshot in greyscale, or you can't tell tom thumb from blackcurrant, the page still reads correctly.

The mapping lives in one place: `STATES` in [`ui/theme.py`](../ui/theme.py). Nothing else defines a state
colour. CSS gets them as `--nr-st-<state>-fill / -text / -border / -mark` and the classes `.nr-st-<state>` in
[`ui/styles.css`](../ui/styles.css). The graph and the charts import them directly. `tests/test_states.py` checks
the mapping against this page and checks contrast.

## Logo

<img src="assets/neuroroute-logo.svg" alt="" width="64"> <img src="assets/neuroroute-favicon.svg" alt="" width="32">

The mark is a four-point **anzac** star (the ✦ used across the UI) on a **blackcurrant** tile, reached by a short
two-node routing path in a quieter anzac: the cheap path climbing to a confident answer. `ui/brand.py` draws it from
the palette tokens, at any size:
- `logo_svg()`: the full mark;
- `favicon_svg()`: the star alone, legible at 16–32 px;
- `header_mark()`: decorative in the app header, beside the name.

`scripts/brand/make_assets.py` renders the files in [assets/](assets/README.md). Don't redraw the mark by hand:
change `ui/brand.py` and regenerate.

## The six core states

| State (key) | Meaning | Fill | Text | Border | Icon | Label | Where you see it |
|---|---|---|---|---|---|---|---|
| `cheap` | easy query, answered on the cheap path | tom_thumb `#2F4534` | almond_cream | tom_thumb/almond mix | ⬇ down arrow | **cheap path** | "No escalation needed" banner; Easy tier in charts |
| `saved` | cost saved (cache hit, cheaper than always-large) | tom_thumb | almond_cream | tom_thumb/almond mix | ⬇ down arrow | **cost saved** | semantic-cache banner, savings meter, Pareto target zone |
| `active` | normal active node / moderate query | blackcurrant `#44345F` | almond_cream | **anzac** `#DFA651` | ● dot | **running** | graph nodes while running; Moderate tier in charts |
| `escalated` | the router moved up a tier | prairie_sand `#9A461F` | text_strong (light almond cream), bold | prairie/anzac mix | ⬆ up arrow | **escalated** | escalation banner and bar, escalated graph nodes, confidence bar below threshold |
| `high_risk` | high-stakes query | persian_plum `#6B1B34` | almond_cream | plum/almond mix | ⛨ shield | **high risk** | "ESCALATED UP FRONT" banner, the query node in the graph, answer card badge, High-risk tier in charts |
| `review` | needs human review | persian_plum | almond_cream | plum/almond mix | ⛨ shield | **needs human review** | the human-review banner and status, the answer node in the graph |
| `done` | verified / done | tom_thumb | almond_cream | tom_thumb/almond mix | ✓ check | **verified** | finished graph nodes, "verified: confident" status, supported claims, confidence bar at threshold |
| `highlight` | primary buttons and highlights | anzac `#DFA651` | near-black `#1E1830` | anzac | ✦ spark | **highlight** | primary buttons, the hero tile before the first query, the query node in the graph |

`cheap`/`saved` and `high_risk`/`review` share colours on purpose: they mean the same thing to the reader
(money saved, a person should be careful). Their icon is the same too. The label tells them apart.

## Supporting states

These fill the gaps the core six leave. They reuse the same palette, so they add no new colours.

| State (key) | Fill | Text | Icon | Label | Use |
|---|---|---|---|---|---|
| `simulated` | anzac | near-black | ⚠ warning | **simulated** | the SIMULATED banner and tag in mock mode |
| `pending` | surface `#2A2142`, dashed border | muted | ○ circle | **pending** | graph nodes not reached yet, skipped steps, unsupported claims |
| `reused` | tom_thumb, dashed border | almond_cream | ↺ reuse | **reused (free)** | a step whose output was reused at no cost |
| `error` | surface | almond_cream | ✗ cross | **error** | failed steps, "Live API unavailable" |
| `notice` | blackcurrant, anzac border | almond_cream | ⚠ warning (or a more specific icon) | **notice** | neutral notices: fallback, replay, budget limit, "not escalated", partly supported claims, Streamlit alerts |
| `contradicted` | persian_plum | almond_cream | ✗ cross | **contradicted** | claims the sources contradict |

## Contrast

Text-on-fill ratios (WCAG 2.x), all checked by `python -m ui.theme --check` and `tests/test_states.py`:

| State | Text on fill |
|---|---|
| highlight, simulated (near-black on anzac) | 7.9 : 1 |
| high_risk, review, contradicted | 7.1 : 1 |
| active, notice | 6.8 : 1 |
| cheap, saved, done, reused | 6.4 : 1 |
| escalated (text_strong on prairie sand) | 5.2 : 1 |
| pending (muted on surface) | 5.5 : 1 |

Every state's text passes 4.5 : 1 at any size. The escalated state used to put plain almond cream on prairie sand,
which is 3.98 : 1. That passes only for large text, and graph labels are scaled below that size on narrow panels. The
accessibility audit ([accessibility.md](accessibility.md)) therefore moved it to the `text_strong` token, the
lighter almond cream, without changing the palette. Escalated text stays bold.

### Fills and marks

The fills are dark, so they work as backgrounds behind light text, but a dark fill alone (a dot, a thin bar)
disappears on the near-black page. Each state also has a **mark** colour for that case: the fill itself if it
reaches 3 : 1 against the page, otherwise the fill lightened toward white until it does. The confidence bar fades from fill to mark, using
`done.mark` when the answer meets the threshold and `escalated.mark` when it doesn't.

## Icons

Icons are drawn once, as polygons on a 24 × 24 grid (`ICONS` in `ui/theme.py`), and rendered three ways:

* **Dashboard (HTML):** inline SVG via `theme.icon_svg(name)`, coloured with `currentColor` so it takes the state's
  text colour. `ui/view.badge()` and `ui/view.banner()` always place it next to the label.
* **Execution graph (Graphviz):** a Unicode glyph (`GLYPH`: ✓ ⬆ ⬇ ⛨ ● ○ ↺ ✗ ⚠ ✦) in front of the label, via
  `ui/view._gl()`.
* **Charts (matplotlib):** `theme.icon_path(name)` as a marker. The chart font (DejaVu Sans) has no shield glyph,
  so charts always use the path marker, never the glyph.

## Charts

Charts use the dashboard's palette and are exported at 200 dpi by `eval/plots.py`, `scripts/adaptive_vs_static.py`
and `scripts/bandit_regret.py`, all styled from `CHART` in `ui/theme.py`:

* **Background** near-black (`#1E1830`). **Text** almond cream. **Gridlines and axis lines** almond cream at low
  opacity (12 % and about 30 %). Reference lines (the Pareto frontier, the calibration diagonal, the target-zone
  edges) are almond cream at 55 %.
* **Series colours**: NeuroRoute is **anzac**. The baselines take the palette's other hues, **lifted in OKLCH**
  (same hue, set lightness, minimum chroma; `theme.lift`, `CHART_LIFT`). The raw tokens are too dark for a dark
  page: tom thumb is only 1.6 : 1 against it.

| System | Hue | Chart colour | Marker |
|---|---|---|---|
| NeuroRoute | anzac | anzac (exact token) | ★ star |
| Always small | tom thumb | lifted tom thumb | ● circle |
| Always large | persian plum | lifted persian plum | ■ square |
| Fixed RAG + large | prairie sand | lifted prairie sand | ▲ triangle |
| Kitchen sink | blackcurrant | lifted blackcurrant ("blackcurrant-light") | ✚ plus |
| Learned router (one shot / + escalation), Fixed RAG + medium | almond cream | **outline only** | ▽ / ◇ / ⬡ hollow |

The lifted colours were chosen by searching lightness and chroma with the dataviz palette validator (dark mode, the
chart background as the surface, all pairs). They pass:
- colour-blind separation: ΔE ≥ 9.3 under protan and deutan (target 8);
- normal-vision separation: ΔE ≥ 20 (floor 15);
- contrast ≥ 3 : 1 against the background;
- the lightness band and the chroma floor.

Anzac is the one exception: it stays the exact token as NeuroRoute's colour everywhere, and its lightness sits just
above the band. Almond cream is too close to anzac to be a second fill, so the learned routers are drawn as outlines.

**Colour never works alone.** Every system also has its own marker shape. Every series is **labelled directly**:
there are no legends, and a test fails if a chart calls one. Each chart's **title states its takeaway**, computed
from the data, e.g.:
- "NeuroRoute: 55% of the cost at 142% of the accuracy of always-large";
- "NeuroRoute answers easy questions 2.4× faster than always-large; …";
- "When NeuroRoute is ≥80% confident it is right 99% of the time".

**State colours** mark a state the same way as on the dashboard, with the same lifted hues: the risk tiers in the
latency, threshold and adaptive-threshold charts (`CHART["tiers"]`, with the tier's icon as the marker), and the
Pareto target zone, a tom-thumb tint labelled "⬇ cost saved".

| Tier | State | Chart colour | Marker |
|---|---|---|---|
| easy / low risk | `cheap` | lifted tom thumb | ⬇ |
| moderate / medium risk | `active` | lifted blackcurrant | ● |
| high risk | `high_risk` | lifted persian plum | ⛨ (path marker; the chart font has no shield glyph) |

The **latency chart** is a dot plot: one row per system, one marker per tier at its mean latency, and the tier names
labelled on the NeuroRoute row, so it needs no legend.

## Adding a state

1. Add an entry to `STATES` in `ui/theme.py` built from the palette (no new hex values): `fill`, `text`,
   `border`, `icon` (a key of `ICONS`) and `label`. Set `large_text_only` if the text only passes at 3 : 1.
2. Add a `.nr-st-<state>` rule to `ui/styles.css` that uses the generated `--nr-st-<state>-*` variables.
3. Use it through `badge()` / `banner()` (HTML) or `_gl()` (graph), never a raw colour.
4. Add a row to the tables above, then run `make theme` and `pytest tests/test_states.py tests/test_theme.py`.

## Layout and type (projector)

The dashboard is built to be read from the back of a room.

* **Type**: 18px body text (`FONT_SIZE["md"]`, also the root size). Headings are 28px for sections, 32px for
  the answer and 36px for the name in the header. Nothing is smaller than 14px. The UI uses **Inter**, falling back
  to the system sans-serif offline. **Numbers** (cost, latency, counts and metric values) use **JetBrains Mono**
  with even digit widths, through the `.nr-num` class and the tile, table and metric rules.
* **Spacing**: everything sits on one 8px grid (`SPACE`: 8, 16, 24, 32, 40, 48px). The exceptions are a 4px
  `half` step between an icon and its word, and a 2px `hair` step for focus-ring offsets and optical nudges.
* **Header**: the NeuroRoute name, a one-line tagline and a badge for the provider mode. **⚠ SIMULATED MODE**
  (`simulated` state) means the mock provider; **● LIVE** (`done` colours) means real Groq and Gemini calls.
* **Live Router**: a savings strip across the top, then two rounded panels. On the left, **Ask** holds the examples,
  question, image, budget cap and the Route button; it stays in view while you scroll. On the right, **Live
  execution** holds the answer, banners, execution graph (top to bottom, at its natural size), confidence, claims and
  per-node costs.
* **Chrome**: Streamlit's menu, toolbar, deploy button, status widget, footer and decoration line are hidden. The
  sidebar holds settings only: it starts collapsed, and its arrow at the top left opens it.

### Every size comes from `ui/theme.py`

No colour, font size or spacing value is written anywhere else. `tests/test_theme.py` fails on a raw `px` / `rem` /
`em` in `ui/styles.css`, and on a numeric font size, stroke or gap in the files that draw the UI and charts.

| Scale | Used for | CSS variable |
|---|---|---|
| `SPACE` | padding, margins, gaps (8px grid, plus `half` 4px and `hair` 2px) | `--nr-space-*` |
| `FONT_SIZE`, `FONT_WEIGHT`, `FONT_FAMILY` | dashboard type | `--nr-font-*`, `--nr-weight-*`, `--nr-family-*` |
| `TRACKING` | letter-spacing: `tight` numbers, `snug` headings, `wide` / `caps` / `wider` uppercase labels | `--nr-tracking-*` |
| `RADIUS`, `BORDER`, `SHADOW` | corners, strokes (incl. the 6px card `top` accent), elevation | `--nr-radius-*` … |
| `SIZE` | component dimensions: 48px controls, confidence track, bars, dots, spinner, logo, grid columns, icons | `--nr-size-*` |
| `MOTION` | how far things move when they animate in (`rise`) or are hovered (`lift`) | `--nr-motion-*` |
| `GRAPH` | the Graphviz execution graph: font, font sizes (pt), stroke widths, node and rank spacing | (DOT attributes) |
| `CHART_FONT`, `CHART_SPACE` | matplotlib charts: one type scale (13 → 7 pt) and the title gaps | (matplotlib) |
| `DISPLAY_FONT`, `DISPLAY_SPACE` | the 1600px README banner and demo-video cards | (inline in the scripts) |

`theme.px(token)` turns a px token into an int for APIs that want pixels (the query box height, the logo size).

## Landing view

Before the first query, the right panel answers "what is this?" in about 10 seconds:

1. **One sentence**: NeuroRoute answers every question on the *cheapest path that is still confident*, and climbs to
   retrieval, bigger models and a verifier only when confidence is low or the stakes are high.
2. **The ladder**: small model ($) → RAG + medium ($$) → large model ($$$) → multi-model + verify ($$$$), each rung
   a state badge.
3. **Six example cards**, one per routing behaviour. Each card has a title, the question, one line on what it shows,
   and a coloured **path tag** (a state badge). The whole card is the button, and a click runs it at once.

| Card | Path tag (state) | What it shows |
|---|---|---|
| ⚡ Easy fact | small model (`cheap`) | answered by the cheapest model, first try |
| 📄 Company docs | retrieval → small (`active`) | private documents (RAG), each claim checked |
| 🧮 Math | calculator → small (`cheap`) | exact arithmetic from a tool |
| 💊 Risky medical | 2 models + verifier (`high_risk`) | high stakes: starts at the top |
| 🪜 Forced escalation | small → RAG + medium (`escalated`) | the small model can't answer confidently, so it climbs |
| 💰 Budget-limited | capped at $0.0002 (`notice`, ⊘) | the cap blocks the escalation it would make |

A card sets the budget it needs: Budget-limited turns the cap on at $0.0002, and every other card turns it off. The
savings meter appears with the first result, so the landing page stays uncluttered. The receipt photo (the
image / OCR path) sits beside the question box as a seventh example.

**Budget sliders with a live route label.** Under the max-cost and max-latency sliders, a label shows the route
without a cap and, when the cap is on, what the cap does to it:
- *fits*: same route;
- *starts at …*: a cheaper first tier;
- *escalation blocked* or *shortened*;
- *nothing fits*: no attempt runs.

It updates on every slider move. `NeuroRoute.preview()` plans the route exactly as a run plans its first attempt
(graph builder, high-risk jump, caps, cheaper-tier fallback), using the free rule-based estimate and no model call.

## Components

| Component | Design | Code |
|---|---|---|
| **Execution graph** | Rounded nodes filled by node state (pending, running, verified, escalated, reused, error). Each node shows its component, model, latency · cost, and the state's glyph and word. Data-flow arrows are **anzac**. Escalation edges are **dashed prairie sand**, heavier, and lead into an ESCALATE node. A running node's outline pulses. | `ui/view.graph_dot`, `ESC_EDGE` |
| **Confidence** | One horizontal 0–1 bar with a marker and label at the threshold. It fills in the result's colour: verified (tom thumb) when it meets the threshold, escalated (prairie sand) when it doesn't, with a badge in words. Under it are five signal bars (log-probs, grounding, tool check, verifier, consistency), each with its weight and a note. Signals that didn't apply are dimmed and say why, and the other weighed signals are listed underneath. | `confidence_html`, `signal_bars`, `signals_html` |
| **Banners** | **ESCALATED** (prairie sand, ⬆) and **NEEDS HUMAN REVIEW** (persian plum, ⛨). Each has a title, the path, and **one plain-English sentence**; the full reasoning sits under a collapsed *Why*. A high-risk question planned straight at the top tier uses the high-risk state (plum, shield). | `escalation_html`, `escalation_sentence`, `review_html`, `review_sentence` |
| **Cost meter** | Three big metric cards: **Cost**, **Latency** and **Saved vs always-large**, with values in monospace. The Saved card takes the tom-thumb *cost saved* state when routing was cheaper, and the *notice* state with an up arrow when it cost more. | `app.metric_card`, `app.meter_html` |
| **Per-node table** | Grouped by step under a heading row, with no index column. Numbers are monospace and right-aligned, with a running total and a total row. Status is a state badge. | `node_table_html` |

**Motion.** Effects are kept small, and they play only when content changes: Streamlit swaps an element's HTML only when it differs.
- Banners, the answer card and the confidence panel rise in.
- Bars grow from the left.
- Badges and table rows fade in. Graph nodes do not, because the graph redraws on every live event and would flicker.
- A running graph node's outline breathes.
- All of it is switched off under `prefers-reduced-motion`.

**Contrast note.** Prairie sand on the near-black page is 2.66 : 1, a little under the 3 : 1 usually asked of graphics. Escalation edges are therefore also dashed and heavier (3.2 vs 2.2), and always lead into a labelled ESCALATE node, so they don't rely on colour.
