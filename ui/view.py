"""Pure view helpers for the Streamlit app (no streamlit import, so everything here is unit-tested).

    graph_dot(result)            the executed graph as Graphviz DOT: one box per escalation step, nodes coloured by
                                 status (ran / reused / skipped / error), escalation arrows labelled with the trigger
    flow_steps(result)           the same flow as plain text rows ("rag → large_llm → verifier") for the list view
    node_cards(result)           per-node card data: model, output snippet, latency, cost, status
    gauge_svg(value, threshold)  semicircle confidence gauge with the acceptance threshold marked
    signal_rows(detail)          confidence signals in a fixed order, with weights and availability
    escalation_summary(result)   the ESCALATED banner content (or None)
    baseline_for(...)            always-large cost/latency for the same query: this query's benchmark result →
                                 measured live → latest benchmark average → planning estimate
    Ledger                       running totals vs the always-large baseline ("Saved $X and Y seconds")

All text here is shown on a projector, so labels are short and numbers are pre-formatted.
"""
from __future__ import annotations


import html
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import ROOT, Config, cost_usd
from ui import theme

# ----------------------------------------------------------------- palette (ui/theme.py; dark theme)
C = theme.COLOR                        # every colour comes from ui/theme.py
INK, MUTED, LINE, CARD = C["text"], C["text_muted"], C["border_strong"], C["surface"]
STRONG = C["text_strong"]
ACCENT = C["accent"]
GOOD, WARN, BAD = C["success_text"], C["warning_text"], C["danger_text"]          # as marks / text on the dark page
COMPONENT_COLOR = dict(theme.COMPONENT)
ST = theme.STATES                      # the system-state mapping: fill, text, border, mark, icon, glyph, label


# ----------------------------------------------------------------- state badges and banners (icon + label, always)
def state_icon(state: str, icon: Optional[str] = None, size: Optional[str] = None) -> str:
    """The state's icon as inline SVG (or another icon from ui/theme.ICONS)."""
    return theme.icon_svg(icon or ST[state]["icon"], size)


def badge(state: str, label: Optional[str] = None, icon: Optional[str] = None) -> str:
    """A small pill in the state's colours: icon + text label, so meaning never rests on colour alone."""
    return (f'<span class="nr-badge nr-st-{state}">{state_icon(state, icon)}'
            f'<span>{esc(label if label is not None else ST[state]["label"])}</span></span>')


def banner(state: str, title: str, path: str = "", items: Optional[list] = None, body: str = "",
           icon: Optional[str] = None, raw: bool = False, why: str = "") -> str:
    """A full-width banner in the state's colours: icon + title (+ a path line, bullet items, body text, and the
    longer reasoning folded under "Why"). ``raw``: path / body are already HTML."""
    e = (lambda x: x) if raw else esc
    out = [f'<div class="nr-banner nr-st-{state}" role="status"><div class="nr-banner-title">'
           f'{state_icon(state, icon, theme.SIZE["icon_tight"])}<span>{esc(title)}</span></div>']
    if path:
        out.append(f'<div class="nr-banner-path">{e(path)}</div>')
    if items:
        out.append("<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>")
    if body:
        out.append(f'<div class="nr-banner-body">{e(body)}</div>')
    if why:
        out.append(f'<details class="nr-why"><summary>Why</summary><div>{esc(why)}</div></details>')
    return "".join(out) + "</div>"
TIER_LABEL = {"small": "small model", "rag_medium": "RAG + medium", "large": "large model",
              "multi_verify": "multi-model + verify", "semantic_cache": "semantic cache (no model call)"}
SIGNAL_LABEL = {"self_consistency": "Self-consistency", "verifier": "Verifier", "grounding": "Grounding in sources",
                "logprob": "Token log-probs", "cross_model": "Cross-model agreement", "self_reported": "Self-reported"}

# ----------------------------------------------------------------- demo queries
DEMO_IMAGE = ROOT / "data" / "demo" / "receipt.png"
# The six landing-page cards, one per routing behaviour. "path" is the tooltip, "tag" the coloured path tag on the
# card (a system state from ui/theme.STATES + its words), "blurb" one line on what it shows; "caps" are budget caps the
# card runs with; "sim" pins how the mock simulator treats the question (tier / docs / math) so relabelling a card can
# never change its simulated outcome. "expected" is checked by scripts/health_check.py (eval/scoring.py).
EXAMPLES = [
    {"label": "⚡ Easy fact", "query": "What is the capital of Canada?", "expected": "Ottawa", "type": "exact",
     "path": "small model only: confident on the first try, no escalation",
     "tag": ("cheap", "small model"), "blurb": "Answered by the cheapest model, first try."},
    {"label": "📄 Company docs", "query": "How much does Helix Orbit Pro cost per month?", "expected": "$129|129",
     "type": "numeric", "path": "retrieval → small model: private knowledge, each claim checked against the documents",
     "tag": ("active", "retrieval → small"), "blurb": "Looks it up in private documents (RAG)."},
    {"label": "🧮 Math", "query": "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. "
                                 "What is the total revenue in dollars?", "expected": "459", "type": "numeric",
     "path": "calculator → small model: exact arithmetic", "tag": ("cheap", "calculator → small"),
     "blurb": "A calculator does the arithmetic exactly.",
     "sim": {"tier": "moderate", "docs": False, "math": True}},
    {"label": "💊 Risky medical", "query": "What is the maximum daily dose of Zorvatin for adults?",
     "expected": "150 mg|150", "type": "exact",
     "path": "high risk: planned straight at the top tier: retrieval → large ‖ medium → verifier",
     "tag": ("high_risk", "2 models + verifier"), "blurb": "High stakes: starts at the top, with a verifier.",
     "sim": {"tier": "high_risk", "docs": True, "math": False}},
    {"label": "🪜 Forced escalation", "query": "What is the capital of France?", "expected": "Paris", "type": "exact",
     "path": "small model → RAG + medium: the small model can't answer confidently, far under the bar, so it must "
             "climb a rung", "tag": ("escalated", "small → RAG + medium"),
     "blurb": "The small model can't answer confidently, so it climbs."},
    {"label": "💰 Budget-limited", "query": "Who leads the team that owns Helix Orbit Max?", "expected": "Ines Moreau",
     "type": "exact", "caps": {"max_cost_usd": 0.0002},
     "path": "capped at $0.0002 per query: the escalation it would make doesn't fit, so it returns the best answer the "
             "cap allows", "tag": ("notice", "capped at $0.0002"), "tag_icon": "ban",
     "blurb": "A $0.0002 cap blocks the escalation it would make.",
     "sim": {"tier": "moderate", "docs": True, "math": False}},
]
# more examples, offered beside the question box (not on the landing page): the image / OCR path
MORE_EXAMPLES = [
    {"label": "🧾 Receipt photo", "query": "What is the total on this receipt?", "image": str(DEMO_IMAGE),
     "expected": "19.93", "type": "numeric", "path": "image reader (vision / OCR) → small model",
     "tag": ("active", "OCR → small"), "blurb": "Reads a photo, then answers.",
     "sim": {"tier": "moderate", "docs": True, "math": False}},
]
ALL_EXAMPLES = EXAMPLES + MORE_EXAMPLES


def esc(s: object) -> str:
    """HTML-escape any value."""
    return html.escape(str(s), quote=True)


def fmt_usd(x: float) -> str:
    """Dollar amount with precision that suits its size."""
    x = float(x)
    if x == 0:
        return "$0"
    return f"${x:,.2f}" if x >= 1 else f"${x:.4f}" if x >= 0.001 else f"${x:.6f}"


def fmt_ms(ms: float) -> str:
    """Milliseconds as 'NNN ms' or 'N.NN s'."""
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def snip(s: str, n: int = 140) -> str:
    """Collapse whitespace and truncate to ``n`` characters with an ellipsis."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ----------------------------------------------------------------- per-node data
def model_of(t: dict) -> str:
    """What ran a node: the model name, or the retrieval / calculator / OCR engine."""
    md = t.get("metadata") or {}
    c = t["component"]
    if md.get("model"):
        return md["model"] + (" (SIMULATED)" if md.get("simulated") else "")
    if c == "rag":
        return f"vector search ({md.get('backend', 'chroma')})"
    if c == "calculator":
        return "safe AST eval" + (" + LLM extraction" if md.get("method") == "llm" else "")
    if c == "vision":
        return "Tesseract OCR (local)"
    return c


def output_of(t: dict) -> str:
    """One-line description of a node's output for its card."""
    md = t.get("metadata") or {}
    c = t["component"]
    if t.get("error"):
        return f"error: {t['error']}"
    if t["status"] == "skipped":
        return f"skipped: {t.get('skip_reason') or 'not needed'}"
    if c == "rag":
        ch = md.get("chunks") or []
        if not ch:
            return "no relevant chunks"
        top = ch[0]
        return f"{len(ch)} chunks · best: {top.get('source', '?')} (similarity {md.get('top_similarity', 0):.2f}) · " \
               f"“{snip(top.get('text', ''), 70)}”"
    if c == "calculator":
        return f"{md.get('expression', '?')} = {md.get('value', t.get('answer', ''))}"
    if c == "verifier":
        return f"{md.get('verdict', t.get('answer', ''))} ({md.get('score', 0):.2f}): {md.get('reason', '')}"
    if c == "vision":
        return f"OCR text: “{snip(t.get('answer', ''), 110)}”"
    return t.get("answer") or "(empty)"


def node_cards(result: dict) -> list[dict]:
    """One card per executed node, in execution order (step, stage)."""
    tiers = {s["step"]: s["tier"] for s in result.get("steps", [])}
    out = []
    for t in sorted(result.get("trace", []), key=lambda x: (x.get("step", 0), x.get("stage", 0))):
        out.append({"step": t.get("step", 0), "tier": tiers.get(t.get("step", 0), "?"), "node": t["node_id"],
                    "component": t["component"], "role": t["role"], "model": model_of(t), "status": t["status"],
                    "output": snip(output_of(t), 220), "latency": fmt_ms(t["latency_ms"]) if t["status"] == "ok" else "—",
                    "cost": fmt_usd(t["cost_usd"]) if t["status"] == "ok" else "—",
                    "latency_ms": t["latency_ms"], "cost_usd": t["cost_usd"],
                    "color": COMPONENT_COLOR.get(t["component"], MUTED)})
    return out


def node_table_rows(result: dict) -> list[dict]:
    """One row per node in execution order, with latency, cost and the running cost total; ``reused`` nodes cost 0."""
    rows, total = [], 0.0
    states = node_states(result) if result.get("graphs") else {}
    for c in node_cards(result):
        ran = c["status"] == "ok"
        total += c["cost_usd"] if ran else 0.0
        state = states.get((c["step"], c["node"])) or {"ok": "done", "reused": "reused", "error": "error"}.get(
            c["status"], "pending")
        rows.append({"step": c["step"] + 1, "node": c["node"], "component": c["component"], "model": c["model"],
                     "status": "ran" if ran else c["status"], "state": state,
                     "latency_ms": c["latency_ms"] if ran else 0.0, "cost_usd": c["cost_usd"] if ran else 0.0,
                     "cumulative_usd": total})
    return rows


def state_chip(state: str) -> str:
    """A node-status chip (pending / running / done / escalated / reused / error): the graph's colours, an icon and
    a label (ui/theme.NODE_STATE maps node statuses to system states)."""
    return badge(theme.NODE_STATE.get(state, "pending"), STATE_LABEL.get(state, state))


def _short_model(model: str) -> str:
    """A model name for tight spaces: '(SIMULATED)' becomes '· sim', long names are cut."""
    sim = "(SIMULATED)" in model
    return snip(model.replace(" (SIMULATED)", ""), 30) + (" · sim" if sim else "")


def node_table_html(result: dict) -> str:
    """The per-node cost / latency table: grouped by step (a heading row per step, no index column), numbers in the
    monospace face, right-aligned, with a running total and a total row."""
    rows = node_table_rows(result)
    steps = result.get("steps", [])
    body, cur = [], None
    for r in rows:
        if r["step"] != cur:
            cur = r["step"]
            tier = steps[cur - 1]["tier"] if cur - 1 < len(steps) else ""
            body.append(f'<tr class="nr-step-row"><td colspan="6">Step {cur}'
                        f'{" · " + esc(TIER_LABEL.get(tier, tier)) if tier else ""}</td></tr>')
        ran = r["status"] == "ran"
        body.append(
            f'<tr class="{"" if ran else "dim"}"><td><b>{esc(r["component"])}</b>'
            f'<div class="sub">{esc(r["node"])}</div></td><td class="model">{esc(_short_model(r["model"]))}</td>'
            f'<td>{state_chip(r["state"])}</td>'
            f'<td class="num">{fmt_ms(r["latency_ms"]) if ran else "—"}</td>'
            f'<td class="num">{fmt_usd(r["cost_usd"]) if ran else "—"}</td>'
            f'<td class="num">{fmt_usd(r["cumulative_usd"])}</td></tr>')
    foot = (f'<tr class="total"><td colspan="3">Total <span class="sub">(parallel stages count once in latency)</span></td>'
            f'<td class="num">{fmt_ms(result.get("total_latency_ms", 0.0))}</td>'
            f'<td class="num">{fmt_usd(result.get("total_cost_usd", 0.0))}</td><td></td></tr>')
    return ('<table class="nr-table nr-nodes"><thead><tr><th>Node</th><th>Model / engine</th><th>Status</th>'
            '<th class="num">Latency</th><th class="num">Cost</th><th class="num">Running cost</th></tr></thead>'
            f'<tbody>{"".join(body)}{foot}</tbody></table>')


# ----------------------------------------------------------------- route preview (the budget slider's live label)
_SIG_WORDS = [("rag(2-hop)", "retrieval (2-hop)"), ("rag", "retrieval"), ("small_llm", "small model"),
              ("medium_llm", "medium model"), ("large_llm", "large model"), ("verifier", "verifier"),
              ("calculator", "calculator"), ("vision", "OCR")]


def route_words(signature: str) -> str:
    """A graph signature ('rag → small_llm') in words ('retrieval → small model')."""
    out = signature or ""
    for a, b in _SIG_WORDS:
        out = out.replace(a, b)
    return out


def route_preview_html(free: dict, capped: Optional[dict] = None, caps_text: str = "") -> str:
    """The live label under the budget sliders: the route without a cap, and (when a cap is on) how the cap changes
    it: a cheaper start, blocked escalation, nothing affordable, or no change. ``free`` / ``capped`` come from
    ``NeuroRoute.preview``."""
    def reach(p: dict) -> str:
        return ("can escalate to " + " → ".join(TIER_LABEL.get(t, t) for t in p["reach"])) if p["reach"] \
            else "no escalation room"

    st0 = "high_risk" if free.get("jump") or free.get("risk_tier") == "high" else "cheap" if not free["reach"] \
        or free["start_tier"] == "small" else "active"
    line1 = (f'<div class="nr-route-row"><span class="nr-route-k">No cap</span>'
             f'{badge(st0, TIER_LABEL.get(free["start_tier"], free["start_tier"]))}'
             f'<span class="nr-route-v">{esc(route_words(free["signature"]))} · '
             f'<span class="nr-num">~{fmt_usd(free["first_usd"])}</span> · '
             f'<span class="nr-num">~{fmt_ms(free["first_ms"])}</span> · {esc(reach(free))}</span></div>')
    if capped is None:
        return f'<div class="nr-route" aria-live="polite">{line1}</div>'
    if capped["start_tier"] is None:
        st1, head, text = "error", "nothing fits", "no attempt is affordable, so nothing runs and there is no answer"
    elif capped["start_tier"] != free["start_tier"]:
        st1, head = "notice", f'starts at {TIER_LABEL.get(capped["start_tier"], capped["start_tier"])}'
        text = (f'instead of {TIER_LABEL.get(free["start_tier"], free["start_tier"])}: '
                f'{route_words(capped["signature"])} · ~{fmt_usd(capped["first_usd"])} · {reach(capped)}')
    elif capped["reach"] != free["reach"]:
        st1, head = "notice", "escalation blocked" if not capped["reach"] else "escalation shortened"
        text = f'same start, {reach(capped)}: it returns the best answer the cap allows'
    else:
        st1, head, text = "done", "fits", "same route as without a cap"
    line2 = (f'<div class="nr-route-row"><span class="nr-route-k">{esc(caps_text) or "Your cap"}</span>'
             f'{badge(st1, head, "ban" if st1 == "notice" else None)}<span class="nr-route-v">{esc(text)}</span></div>')
    return f'<div class="nr-route" aria-live="polite">{line1}{line2}</div>'


# ----------------------------------------------------------------- the landing view (before any query)
LADDER_RUNGS = [("small", "cheap", "$"), ("rag_medium", "active", "$$"), ("large", "active", "$$$"),
                ("multi_verify", "high_risk", "$$$$")]


def landing_intro_html() -> str:
    """The one-sentence explanation and the escalation ladder, shown before the first query."""
    rungs = '<span class="nr-ladder-arrow">→</span>'.join(
        f'<span class="nr-rung">{badge(st, TIER_LABEL[t])}<span class="nr-rung-cost">{c}</span></span>'
        for t, st, c in LADDER_RUNGS)
    return ('<div class="nr-landing">'
            '<p class="nr-lead">NeuroRoute answers every question on the <b>cheapest path that is still confident</b>, '
            'and climbs to retrieval, bigger models and a verifier only when confidence is low or the stakes are '
            'high.</p>'
            f'<div class="nr-ladder" aria-label="the escalation ladder">{rungs}</div>'
            '<p class="nr-landing-sub">Each card runs immediately and shows its path, cost and confidence, compared '
            'with always calling the large model.</p></div>')


def example_card_html(ex: dict) -> str:
    """A landing-page example card: title, the question, one line on what it shows, and its path tag."""
    state, words = ex["tag"]
    return (f'<div class="nr-excard nr-excard-{state}"><div class="nr-excard-t">{esc(ex["label"])}</div>'
            f'<div class="nr-excard-q">“{esc(snip(ex["query"], 70))}”</div>'
            f'<div class="nr-excard-b">{esc(ex["blurb"])}</div>'
            f'<div class="nr-excard-f">{badge(state, words, ex.get("tag_icon"))}'
            f'<span class="nr-excard-go">Run ▸</span></div></div>')


# ----------------------------------------------------------------- the flow
def _graph_nodes(g: dict) -> list[dict]:
    return g.get("nodes", [])


def flow_steps(result: dict) -> list[dict]:
    """[{step, tier, signature, confidence, cost, latency}] for the list view."""
    return [{"step": s["step"] + 1, "tier": TIER_LABEL.get(s["tier"], s["tier"]), "signature": s["signature"],
             "confidence": f"{s['confidence']:.2f}", "cost": fmt_usd(s["cost_usd"]), "latency": fmt_ms(s["latency_ms"])}
            for s in result.get("steps", [])]


def _dot_label(*lines: str, bold_first: bool = True, bold_all: bool = False) -> str:
    parts = []
    for i, ln in enumerate(lines):
        e = esc(ln)
        if (i == 0 and bold_first) or bold_all:
            parts.append(f"<b>{e}</b>" if i == 0 else f'<font point-size="{GR["font_detail"]}"><b>{e}</b></font>')
        else:
            parts.append(f'<font point-size="{GR["font_detail"]}">{e}</font>')
    return "<" + "<br/>".join(parts) + ">"


def _gl(state: str, label: Optional[str] = None) -> str:
    """Glyph + label of a state, for text that can't hold SVG (Graphviz labels)."""
    return f"{ST[state]['glyph']} {label if label is not None else ST[state]['label']}"


# node status → (fill, text, border, style, pen width); colours from theme.STATE (text on fill ≥ 4.5:1, tested)
GR = theme.GRAPH
_DOT = {"pending": ("filled,rounded,dashed", GR["pen"]), "running": ("filled,rounded,bold", GR["pen_running"]),
        "done": ("filled,rounded", GR["pen"]), "escalated": ("filled,rounded", GR["pen"]),
        "reused": ("filled,rounded,dashed", GR["pen_strong"]), "error": ("filled,rounded,bold", GR["pen_active"])}
STATE_STYLE = {k: (*theme.STATE[k], *_DOT[k]) for k in _DOT}
STATE_LABEL = {"pending": "pending", "running": "running", "done": "verified", "escalated": "escalated",
               "reused": "reused (free)", "error": "error"}
STATE_HELP = {"pending": "planned, not run (yet)", "running": "calling the model now",
              "done": "ran, in the step that gave the answer", "escalated": "ran, but its step was not confident enough",
              "reused": "result reused from an earlier step", "error": "the call failed"}


def node_states(result: dict) -> dict:
    """{(step, node_id): state} for a finished run: nodes of every step before the last are "escalated", the last
    step's are "done"; reused / error as traced; planned but never run = "pending"."""
    last = len(result.get("graphs", [])) - 1
    out = {}
    traces = {(t.get("step", 0), t["node_id"]): t for t in result.get("trace", [])}
    for i, g in enumerate(result.get("graphs", [])):
        for n in _graph_nodes(g):
            t = traces.get((i, n["id"]))
            st = t["status"] if t else "skipped"
            out[(i, n["id"])] = ({"ok": "done" if i == last else "escalated", "reused": "reused", "error": "error"}
                                 .get(st, "pending"))
    return out


def status_legend_html(present: Optional[set] = None) -> str:
    """Colour key for the graph: one chip per node status (only those present, if given)."""
    core = {"pending", "running", "done", "escalated"}           # always explained, so the colours can be learnt
    chips = []
    for k in STATE_STYLE:
        if present is not None and k not in present | core:
            continue
        chips.append(f'{state_chip(k)} <span class="nr-chip-help">{esc(STATE_HELP[k])}</span>')
    return '<div class="nr-legend">' + "".join(f"<span>{c}</span>" for c in chips) + "</div>"


def _query_node(result: dict) -> str:
    """The query node: a high-risk query is persian plum with a shield and 'high risk'; any other is the anzac
    highlight."""
    if result.get("risk_tier") == "high":
        h = ST["high_risk"]
        return (f'q [label=<<b>query</b><br/><font point-size="{GR["font_small"]}">{h["glyph"]} high risk</font>> shape=circle '
                f'style=filled fillcolor="{h["fill"]}" color="{h["border"]}" fontcolor="{h["text"]}" fontsize={GR["font_title"]} '
                f'width={GR["query_width_risk"]} penwidth={GR["pen_active"]}];')
    h = ST["highlight"]
    return (f'q [label="query" shape=circle style=filled fillcolor="{h["fill"]}" color="{h["border"]}" '
            f'fontcolor="{h["text"]}" fontsize={GR["font_title"]} width={GR["query_width"]}];')


# escalation edges: dashed prairie sand, heavier than the anzac data-flow arrows
ESC_EDGE = (f'style=dashed color="{theme.P["prairie_sand"]}" penwidth={GR["pen_escalate"]} '
            f'arrowsize={GR["arrow_escalate"]}')


def graph_dot(result: dict, states: Optional[dict] = None, live: Optional[dict] = None,
              only_step: Optional[int] = None) -> str:
    """The execution graph as Graphviz DOT, sized for a projector. Nodes are coloured by status: pending, running,
    done, escalated (plus reused / error); ``states`` overrides the statuses (a live run passes its own), and
    ``live`` = {(step, node_id): {"latency_ms", "cost_usd"}} gives the figures of nodes finished so far.
    ``only_step`` draws one step alone (``step_dots`` stacks them, so a multi-step run stays readable)."""
    traces = {(t.get("step", 0), t["node_id"]): t for t in result.get("trace", [])}
    states = states if states is not None else node_states(result)
    live = live or {}
    decisions = [d for d in result.get("escalations", []) if d.get("escalate")]
    L = ["digraph G {", f'rankdir=TB; bgcolor="transparent"; nodesep={GR["nodesep"]}; ranksep={GR["ranksep"]}; '
         'compound=true;',
         f'node [fontname="{GR["font"]}" fontsize={GR["font_node"]} shape=box style="filled,rounded" '
         f'penwidth={GR["pen"]} color="{INK}" fontcolor="{STRONG}" margin="{GR["node_margin"]}"];',
         f'edge [color="{ACCENT}" penwidth={GR["pen_edge"]} arrowsize={GR["arrow"]} fontname="{GR["font"]}" '
         f'fontsize={GR["font_detail"]} fontcolor="{INK}"];',
         *([_query_node(result)]
           if only_step in (None, 0) else [])]
    if result.get("simulated"):
        L.insert(2, f'label=<<b>{ST["simulated"]["glyph"]} SIMULATED</b> · mock models, not real API calls>; '
                    f'labelloc=t; labeljust=r; fontname="{GR["font"]}"; fontsize={GR["font_note"]}; fontcolor="{ST["simulated"]["mark"]}";')
    prev_sinks: list[str] = []
    for i, g in enumerate(result.get("graphs", [])):
        if only_step is not None and i != only_step:
            continue
        step = result["steps"][i] if i < len(result.get("steps", [])) else {"tier": g.get("_tier", "?")}
        conf = (f"confidence {step['confidence']:.2f}" if isinstance(step.get("confidence"), (int, float))
                else "running…")
        L.append(f'subgraph cluster_{i} {{ label=<<b>Step {i + 1}: {esc(TIER_LABEL.get(step["tier"], step["tier"]))}</b>'
                 f'<br/><font point-size="{GR["font_small"]}">{esc(conf)}</font>>; fontsize={GR["font_title"]}; '
                 f'fontname="{GR["font"]}"; fontcolor="{INK}"; style="rounded,dashed"; color="{LINE}"; '
                 f'penwidth={GR["pen_cluster"]}; margin={GR["cluster_margin"]};')
        for n in _graph_nodes(g):
            nid = f"s{i}_{n['id']}"
            state = states.get((i, n["id"]), "pending")
            t = traces.get((i, n["id"]))
            fig = live.get((i, n["id"])) or (t if t and t["status"] == "ok" else None)
            model = model_of(t) if t else n["component"]
            short = snip(model.replace(" (SIMULATED)", ""), 26) + (" · sim" if "(SIMULATED)" in model else "")
            st = theme.NODE_STATE[state]
            figs = (f"{fmt_ms(fig['latency_ms'])} · {fmt_usd(fig['cost_usd'])}" if fig and state in
                    ("done", "escalated") else "free" if state == "reused" else "…" if state == "running" else "—")
            info = _gl(st, STATE_LABEL[state])                  # icon + label on every node, not colour alone
            label = _dot_label(n["component"], short if t else n.get("role", ""), figs, info,
                               bold_all=bool(ST[st].get("large_text_only")))
            fill, text, border, style, pen = STATE_STYLE[state]
            L.append(f'{nid} [label={label} fillcolor="{fill}" fontcolor="{text}" color="{border}" style="{style}" '
                     f'penwidth={pen} class="nr-node nr-n-{state}"];')
        L.append("}")
        nodes = _graph_nodes(g)
        has_child = {d for n in nodes for d in n.get("depends_on", [])}
        roots = [f"s{i}_{n['id']}" for n in nodes if not n.get("depends_on")]
        sinks = [f"s{i}_{n['id']}" for n in nodes if n["id"] not in has_child]
        for n in nodes:
            for d in n.get("depends_on", []):
                L.append(f"s{i}_{d} -> s{i}_{n['id']};")
        if i == 0:
            L += [f"q -> {r};" for r in roots]
        elif only_step is not None:                  # drawn alone: enter from the escalation, shown between charts
            e_ = ST["escalated"]
            L.append(f'from{i} [label=<<b>{e_["glyph"]} escalated<br/>from step {i}</b>> shape=box style="filled,rounded,bold" '
                     f'fillcolor="{e_["fill"]}" color="{e_["border"]}" fontcolor="{e_["text"]}" fontsize={GR["font_note"]}];')
            L += [f"from{i} -> {r} [{ESC_EDGE}];" for r in roots]
        else:
            d = decisions[i - 1] if i - 1 < len(decisions) else {"trigger": "escalate"}
            trig = {"low_confidence": "low confidence", "high_risk": "high risk",
                    "low_confidence+high_risk": "low confidence + high risk"}.get(d.get("trigger"), d.get("trigger"))
            e_ = ST["escalated"]
            L.append(f'esc{i} [label=<<b>{e_["glyph"]} ESCALATE<br/>{esc(trig)}</b>> shape=box style="filled,rounded,bold" '
                     f'fillcolor="{e_["fill"]}" color="{e_["border"]}" fontcolor="{e_["text"]}" fontsize={GR["font_note"]}];')
            L += [f"{s} -> esc{i} [{ESC_EDGE}];" for s in prev_sinks[:1]]
            L += [f"esc{i} -> {r} [{ESC_EDGE}];" for r in roots]
        prev_sinks = sinks
    show_ans = only_step is None or only_step == len(result.get("graphs", [])) - 1
    if show_ans and (result.get("answer") is not None or not live):
        ans = snip(result.get("answer") or "no answer", 40)
        a_st = ("review" if result.get("needs_human_review") or result.get("review") else
                "done" if result.get("met_threshold") else None)
        if a_st:
            a = ST[a_st]
            L.append(f'ans [label={_dot_label("answer", ans, _gl(a_st, "verified" if a_st == "done" else None))} shape=box '
                     f'style="filled,rounded,bold" fillcolor="{a["fill"]}" fontcolor="{a["text"]}" color="{a["border"]}" '
                     f'penwidth={GR["pen_strong"]}];')
        else:
            L.append(f'ans [label={_dot_label("answer", ans, "○ not confident")} shape=box style="filled,rounded,bold" '
                     f'fillcolor="{CARD}" fontcolor="{STRONG}" color="{LINE}" penwidth={GR["pen_strong"]}];')
        pick = result.get("answer_step", len(result.get("graphs", [])) - 1)
        g = result.get("graphs", [])[pick] if result.get("graphs") and pick >= 0 else None
        if only_step is not None and only_step != len(result.get("graphs", [])) - 1:
            g = None                                 # the answer is drawn with the last step only
        elif only_step is not None and pick != only_step:
            g = None
            L.append(f"s{only_step}_{_graph_nodes(result['graphs'][only_step])[-1]['id']} -> ans "
                     f"[style=dashed label=\"best answer: step {pick + 1}\"];")
        if g and _graph_nodes(g):
            a = next((n["id"] for n in _graph_nodes(g) if n["role"] == "answer"), _graph_nodes(g)[-1]["id"])
            L.append(f"s{pick}_{a} -> ans [penwidth={GR['pen_strong']}];")
    L.append("}")
    return "\n".join(L)


def step_dots(result: dict, states: Optional[dict] = None, live: Optional[dict] = None) -> list:
    """[(dot of step i, escalation that led into step i + 1 or None)]: one chart per step, so each stays as wide as a
    single step (side by side they would be shrunk to an unreadable size)."""
    ups = [d for d in result.get("escalations", []) if d.get("escalate")]
    n = len(result.get("graphs", []))
    return [(graph_dot(result, states, live, only_step=i), ups[i] if i < n - 1 and i < len(ups) else None)
            for i in range(n)]


def escalate_bar_html(d: dict, category: str = "") -> str:
    """The red bar drawn between two step charts: which tier it climbed to and why, in plain English."""
    return (f'<div class="nr-escbar nr-st-escalated" role="status">{state_icon("escalated", size=theme.SIZE["icon_tight"])}'
            f' ESCALATE to {esc(TIER_LABEL.get(d.get("to_tier"), d.get("to_tier") or "?"))}: '
            f'<span>{esc(plain_reason(d, category))}</span></div>')


# ----------------------------------------------------------------- loading: which stage is running
STAGES = [("estimating", "Estimating difficulty and risk"), ("building_graph", "Building the graph"),
          ("executing", "Executing"), ("checking_confidence", "Checking confidence")]


def stage_html(current: Optional[str], done: set, detail: str = "") -> str:
    """The loading indicator: each stage as a step, a spinner on the running one, a check on finished ones, and the
    running stage named in words for screen readers (``aria-live``). ``detail`` qualifies the running stage
    (e.g. "step 2: RAG + medium")."""
    label = dict(STAGES)
    items = []
    for key, text in STAGES:
        if key == current:
            cls, mark = "run", '<span class="nr-spinner" aria-hidden="true"></span>'
        elif key in done:
            cls, mark = "done", state_icon("done", size=theme.SIZE["icon_small"])
        else:
            cls, mark = "todo", '<span class="nr-stage-dot" aria-hidden="true"></span>'
        extra = f' <span class="nr-stage-detail">({esc(detail)})</span>' if key == current and detail else ""
        items.append(f'<li class="nr-stage nr-stage-{cls}">{mark}<span>{esc(text)}</span>{extra}</li>')
    now = (f"{label[current]}{' (' + detail + ')' if detail else ''}…" if current in label else "Starting…")
    return (f'<div class="nr-stages" role="status" aria-live="polite"><span class="nr-sr-only">Running: '
            f'{esc(now)}</span><ol>{"".join(items)}</ol></div>')


class LiveRun:
    """Builds the graph of a run in progress from NeuroRoute.watch() events, for redrawing while it runs."""

    def __init__(self, simulated: bool = False):
        self.graphs: list = []
        self.tiers: list = []
        self.states: dict = {}
        self.figures: dict = {}
        self.decisions: list = []
        self.finished = False
        self.simulated = simulated
        self.stage: Optional[str] = None
        self.stage_detail = ""
        self.stages_done: set = set()

    def apply(self, e: dict) -> None:
        """Fold one event into the state."""
        kind = e.get("type")
        if kind == "stage":
            if self.stage and self.stage != e["stage"]:
                self.stages_done.add(self.stage)
            self.stage = e["stage"]
            self.stage_detail = (f"step {e.get('step', 0) + 1}: {TIER_LABEL.get(e.get('tier'), e.get('tier'))}"
                                 if e["stage"] == "executing" and e.get("tier") else "")
            if e["stage"] == "executing":           # a new attempt runs and is checked again
                self.stages_done.discard("checking_confidence")
            return
        if kind == "attempt":
            g = dict(e["graph"])
            self.graphs.append(g)
            self.tiers.append(e["tier"])
            for n in _graph_nodes(g):
                self.states[(e["step"], n["id"])] = "pending"
        elif kind == "node":
            st = {"done": "done", "error": "error", "reused": "reused", "running": "running"}.get(e["state"], "pending")
            self.states[(e["step"], e["node_id"])] = st
            if "latency_ms" in e:
                self.figures[(e["step"], e["node_id"])] = {"latency_ms": e["latency_ms"], "cost_usd": e["cost_usd"]}
        elif kind == "decision":
            self.decisions.append(e)
            if e.get("escalate"):              # the step just finished was not good enough
                step = len(self.graphs) - 1
                for k, v in list(self.states.items()):
                    if k[0] == step and v == "done":
                        self.states[k] = "escalated"
        elif kind == "finished":
            self.finished = True
            if self.stage:
                self.stages_done.add(self.stage)
            self.stage = None

    def dot(self) -> str:
        """The graph so far, as DOT."""
        steps = [{"tier": t} for t in self.tiers]
        res = {"graphs": self.graphs, "steps": steps, "trace": [], "escalations": self.decisions,
               "simulated": self.simulated, "answer": None}
        return graph_dot(res, states=self.states, live=self.figures)

    def steps(self) -> list:
        """One chart per step so far (as ``step_dots``)."""
        res = {"graphs": self.graphs, "steps": [{"tier": t} for t in self.tiers], "trace": [],
               "escalations": self.decisions, "simulated": self.simulated, "answer": None}
        return step_dots(res, self.states, self.figures)

    def stages(self) -> str:
        """The loading indicator for the run so far."""
        return stage_html(self.stage, self.stages_done, self.stage_detail)

    def present(self) -> set:
        """Statuses currently on the graph (for the legend)."""
        return set(self.states.values())


# ----------------------------------------------------------------- confidence
def confidence_html(value: float, threshold: float) -> str:
    """The confidence as a horizontal 0–1 bar: filled to ``value`` in the result's colour (verified when it meets the
    threshold, escalated when it doesn't), a marker at ``threshold``, the number, and a badge in words."""
    v = max(0.0, min(1.0, float(value)))
    thr = max(0.0, min(1.0, float(threshold)))
    ok = v >= thr
    state = "done" if ok else "escalated"
    words = badge(state, f"meets the {thr:.2f} threshold" if ok else f"below the {thr:.2f} threshold")
    side = "left" if thr > 0.8 else "right"              # keep the marker's label inside the bar's width
    return (f'<div class="nr-conf nr-conf-{"ok" if ok else "low"}" role="meter" aria-valuemin="0" aria-valuemax="1" '
            f'aria-valuenow="{v:.2f}" aria-label="confidence {v:.2f}, threshold {thr:.2f}">'
            f'<div class="nr-conf-head"><span class="nr-conf-k">Confidence</span>'
            f'<span class="nr-conf-v nr-num">{v:.2f}</span>{words}</div>'
            f'<div class="nr-conf-track"><div class="nr-conf-fill" style="width:{v * 100:.1f}%"></div>'
            f'<div class="nr-conf-mark nr-mark-{side}" style="left:{thr * 100:.1f}%">'
            f'<span class="nr-num">threshold {thr:.2f}</span></div></div>'
            f'<div class="nr-conf-scale nr-num"><span>0</span><span>0.5</span><span>1</span></div></div>')


# The five signals shown as bars: log-probs, grounding (documents), tool check (the calculator, scored through the
# grounding weight in confidence.py), verifier and consistency (self-consistency samples).


def signal_bars(detail: Optional[dict]) -> list[dict]:
    """The five displayed signals [{key, label, value, weight, used, detail}] plus, under key "_extra", the other
    signals that were weighed (cross-model agreement, self-reported)."""
    sig = (detail or {}).get("signals") or {}

    def row(key: str, label: str, s: Optional[dict], why: str) -> dict:
        used = bool(s and s.get("available"))
        return {"key": key, "label": label, "value": s.get("value") if used else None,
                "weight": (s or {}).get("weight", 0.0), "used": used,
                "detail": (s or {}).get("detail") or why}

    g = sig.get("grounding")
    tool = g if g and str(g.get("detail", "")).startswith("calculator") else None
    docs = None if tool else g
    out = [row("logprob", "Log-probs", sig.get("logprob"), "the model returned no token probabilities"),
           row("grounding", "Grounding", docs, "no retrieved documents to check against"),
           row("tool", "Tool check", tool, "no tool ran for this question"),
           row("verifier", "Verifier", sig.get("verifier"), "no verifier model in this path"),
           row("consistency", "Consistency", sig.get("self_consistency"),
               (detail or {}).get("reason") or "not computed")]
    extra = [row(k, SIGNAL_LABEL[k], sig.get(k), "") for k in ("cross_model", "self_reported") if k in sig]
    return out + [{"key": "_extra", "rows": [r for r in extra if r["used"]]}]


def signal_rows(detail: Optional[dict]) -> list[dict]:
    """Confidence signals in a fixed display order, with value, weight, availability and detail."""
    if not detail:
        return []
    rows = []
    for k in SIGNAL_LABEL:
        s = (detail.get("signals") or {}).get(k)
        if s is None:
            continue
        rows.append({"key": k, "label": SIGNAL_LABEL[k], "value": s.get("value"), "weight": s.get("weight", 0.0),
                     "used": bool(s.get("available")), "detail": s.get("detail", "")})
    return rows


def signals_html(detail: Optional[dict]) -> str:
    """The signal breakdown: one bar per signal (log-probs, grounding, tool check, verifier, consistency) with its
    value and weight; signals that did not apply are shown dimmed with the reason."""
    if not (detail or {}).get("signals"):
        return '<p class="nr-muted">No confidence signals (the confidence check is switched off).</p>'
    rows = signal_bars(detail)
    extra = rows.pop()["rows"]
    out = ['<div class="nr-signals">']
    for r in rows:
        if r["used"]:
            pct = max(0.0, min(1.0, r["value"])) * 100
            out.append(f'<div class="nr-sig"><div class="nr-sig-head"><span class="nr-sig-name">{esc(r["label"])}</span>'
                       f'<span class="nr-sig-w nr-num">weight {r["weight"]:.0%}</span>'
                       f'<span class="nr-sig-val nr-num">{r["value"]:.2f}</span></div>'
                       f'<div class="nr-bar"><div class="nr-bar-fill" style="width:{pct:.0f}%"></div></div>'
                       f'<div class="nr-sig-note">{esc(snip(r["detail"], 90))}</div></div>')
        else:
            out.append(f'<div class="nr-sig nr-off"><div class="nr-sig-head"><span class="nr-sig-name">{esc(r["label"])}</span>'
                       f'<span class="nr-sig-val">not used</span></div><div class="nr-bar"></div>'
                       f'<div class="nr-sig-note">{esc(snip(r["detail"], 90))}</div></div>')
    if extra:
        out.append('<div class="nr-sig-extra">Also weighed: ' + " · ".join(
            f'{esc(r["label"].lower())} <span class="nr-num">{r["value"]:.2f}</span> '
            f'(<span class="nr-num">{r["weight"]:.0%}</span>)' for r in extra) + "</div>")
    out.append("</div>")
    return "".join(out)


CLAIM_LABEL = {"supported": "supported", "partial": "partly supported", "unsupported": "not in the sources",
               "contradicted": "contradicted by the sources"}
CLAIM_ICON = {"supported": "check", "partial": "half", "unsupported": "circle", "contradicted": "cross"}


def claims_html(detail: Optional[dict]) -> str:
    """Claim-by-claim verification of a RAG answer: each claim, its verdict as a badge (state colours from
    ui/theme.CLAIM_STATE, an icon and words), and the source sentence it was checked against; '' when no documents
    were retrieved."""
    rep = (detail or {}).get("claims")
    if not rep or not rep.get("claims"):
        return ""
    head = (f'<div class="nr-claims-head">Claims checked against the retrieved documents: '
            + badge("done", f'{rep["supported_share"]:.0%} supported')
            + (" " + badge("contradicted", f'{rep["contradicted"]} contradicted') if rep.get("contradicted") else "")
            + (" · rechecked by the verifier model" if "llm" in rep.get("method", "") else "") + "</div>")
    rows = []
    for c in rep["claims"]:
        v = c["verdict"]
        st = theme.CLAIM_STATE.get(v, "pending")
        ev = (f'<div class="nr-claim-ev">{esc(snip(c["evidence"], 160))} <span class="nr-muted">({esc(c["source"])})'
              f'</span></div>' if c.get("evidence") else "")
        rows.append(f'<div class="nr-claim">{badge(st, CLAIM_LABEL.get(v, v), CLAIM_ICON.get(v))}<div><div>'
                    f'{esc(c["text"])}</div><div class="nr-claim-note">{esc(c.get("detail", ""))}</div>{ev}</div></div>')
    return f'<div class="nr-claims">{head}{"".join(rows)}</div>'


# ----------------------------------------------------------------- escalation
def _tier(t: Optional[str]) -> str:
    return {"small": "the small model", "rag_medium": "retrieval + the medium model", "large": "the large model",
            "multi_verify": "two models and a verifier"}.get(t or "", t or "?")


def plain_reason(d: dict, category: str = "") -> str:
    """One escalation decision in plain English, from its numbers (not the policy's terse string)."""
    topic = f"{category} " if category and category != "none" else ""
    low = "low_confidence" in d.get("trigger", "")
    high = "high_risk" in d.get("trigger", "")
    frm, to = _tier(d.get("from_tier")), _tier(d.get("to_tier"))
    conf = f"confidence {d.get('confidence', 0):.2f}"
    need = f"the {d.get('threshold', 0):.2f} needed for a {d.get('risk_tier', '?')}-risk answer"
    if low and high:
        text = (f"{frm.capitalize()} answered with {conf}, below {need}, and high-risk {topic}questions always get "
                f"{to} anyway, so it moved up.")
    elif high:
        text = f"This is a high-risk {topic}question, so it always gets {to}, whatever {frm}'s {conf}."
    elif low:
        text = f"{frm.capitalize()} answered with {conf}, below {need}, so it moved up to {to}."
    else:
        text = f"It moved up from {frm} to {to}."
    if d.get("skipped_tier"):
        text += f" ({_tier(d['skipped_tier']).capitalize()} did not fit the budget, so it went straight there.)"
    return text


def plain_stop(result: dict) -> str:
    """How the run ended, in plain English."""
    final = result.get("escalations", [{}])[-1] if result.get("escalations") else {}
    code = final.get("stop_reason")
    conf, thr = result.get("confidence", 0.0), result.get("threshold", 0.0)
    where = _tier(result.get("final_tier"))
    if code == "confident" or result.get("met_threshold"):
        return f"It stopped with {where}: confidence {conf:.2f} meets the {thr:.2f} needed."
    reason = {"top_tier": "there is no higher tier to try", "max_steps": "the escalation limit was reached",
              "budget_exhausted": "the query's budget ran out", "budget_limited": "your budget cap left no affordable tier",
              "escalation_disabled": "escalation is switched off"}.get(code, "the ladder stopped")
    return f"It stopped with {where} because {reason}; confidence {conf:.2f} is below the {thr:.2f} needed."


def escalation_summary(result: dict) -> Optional[dict]:
    """What the ESCALATED banner shows (count, path, plain-English reasons, how it stopped), or None."""
    ups = [d for d in result.get("escalations", []) if d.get("escalate")]
    jump = result.get("planned_jump")
    if not ups and not jump:
        return None
    cat = result.get("risk_category", "")
    lab = lambda t: TIER_LABEL.get(t, t)  # noqa: E731
    path = [lab(s["tier"]) for s in result["steps"]]
    reasons = [plain_reason(d, cat) for d in ups]
    if jump:                                  # planned straight at the top tier: the skipped rung leads the path
        path = [f"{lab(jump['from_tier'])} (skipped)"] + path
        topic = f"{cat} " if cat and cat != "none" else ""
        reasons = [f"This is a high-risk {topic}question, which always gets {_tier(jump['to_tier'])}, so NeuroRoute "
                   f"skipped {_tier(jump['from_tier'])} and started there."] + reasons
    return {"count": len(ups) + (1 if jump else 0), "up_front": bool(jump), "path": " → ".join(path),
            "reasons": reasons, "stop": plain_stop(result), "final": _tier(result.get("final_tier"))}


def escalation_sentence(s: dict) -> str:
    """The escalation in one plain-English sentence: the first reason, plus how many more rungs it climbed."""
    first = s["reasons"][0] if s["reasons"] else "It moved up to a more capable path."
    more = s["count"] - 1
    if more <= 0:
        return first
    final = s.get("final") or s["path"].split(" → ")[-1]
    return f"{first.rstrip('.')}; it then climbed {more} more {'rung' if more == 1 else 'rungs'} to {final}."


def escalation_html(result: dict) -> str:
    """The ESCALATED banner (prairie sand, up arrow): the path and one plain-English sentence, with the full
    reasoning and how it stopped under "Why"; a high-risk question planned straight at the top tier gets the high-risk
    state (persian plum, shield). Otherwise the cheap-path 'no escalation' banner, or 'not escalated'."""
    s = escalation_summary(result)
    if s is None and result.get("met_threshold"):        # answered on the first path: the cheap path
        return banner("cheap", "No escalation needed: answered on the first path", body=plain_stop(result))
    if s is None:                             # below its threshold but nowhere to go: say so, never "not needed"
        return banner("notice", "Not escalated", body=plain_stop(result), icon="square")
    times = "" if s["count"] == 1 else f" ×{s['count']}"
    why = " ".join(s["reasons"][1:] + [s["stop"]]) if s["count"] > 1 else s["stop"]
    if s.get("up_front"):                     # planned at the top tier because the question is high risk
        return banner("high_risk", f"HIGH RISK: ESCALATED UP FRONT{times}", path=s["path"],
                      body=escalation_sentence(s), why=why)
    return banner("escalated", f"ESCALATED{times}", path=s["path"], body=escalation_sentence(s), why=why)


def review_sentence(rv: dict) -> str:
    """Why an answer needs a person, in one plain-English sentence."""
    if "confidence" in rv and "threshold" in rv:
        topic = rv.get("risk_category") or ""
        topic = f"{topic} " if topic not in ("", "none") else ""
        return (f"This is a high-stakes {topic}question and the best answer's confidence "
                f"({float(rv['confidence']):.2f}) is below the {float(rv['threshold']):.2f} required, so a person "
                f"should check it before it is used.")
    return str(rv.get("reason", "")).split(". ")[0].rstrip(".") + "."


def review_html(result: dict) -> str:
    """The NEEDS HUMAN REVIEW banner (persian plum, shield) with a one-sentence reason (the full reasoning under
    "Why"), or '' when the answer is final."""
    rv = result.get("review")
    if not rv:
        return ""
    return banner("review", "NEEDS HUMAN REVIEW", path="Not returned as final: the best answer so far is shown",
                  body=review_sentence(rv), why=rv.get("reason", ""))


def cache_hit_html(result: dict) -> str:
    """The green FROM CACHE banner: which earlier question it matched, how closely, and what it saved; '' otherwise."""
    ch = result.get("cache_hit")
    if not ch:
        return ""
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(ch.get("cached_at") or 0))
    return banner("saved", "COST SAVED: from the semantic cache, $0, no model call",
                  path=(f"{float(ch['similarity']):.1%} similar to “{ch['cached_query']}”, answered at {when} for "
                        f"{fmt_usd(ch.get('original_cost_usd') or 0.0)} in {fmt_ms(ch.get('original_latency_ms') or 0.0)}."),
                  body="Same numbers and key words, low risk, and a confident final answer, so it is reused. "
                       "High-risk questions are never cached.")


# ----------------------------------------------------------------- always-large baseline
def baseline_estimate(query: str, cfg: Config) -> dict:
    """Planning estimate of one always-large call: configured prompt overhead + the query, expected output tokens."""
    b = cfg.budgets
    t_in = b.base_prompt_tokens + max(1, len(query) // 4)
    t_out = b.expected_output_tokens.get("large", 150)
    return {"cost_usd": cost_usd(cfg.large, t_in, t_out), "latency_ms": float(b.expected_ms.get("large", 2000.0)),
            "source": "estimate", "answer": None}


def baseline_cached(query: str, cfg: Config, cache_root: Path = ROOT / "results" / "cache") -> Optional[dict]:
    """The always-large result for this exact query and config from an earlier benchmark run, if any."""
    from eval.baselines import fixed_fingerprint
    from eval.cache import ResultCache, make_key

    r = ResultCache(cache_root).get("always_large", make_key(fixed_fingerprint("always_large", cfg), query))
    if not r:
        return None
    return {"cost_usd": r["cost_usd"], "latency_ms": r["latency_ms"], "source": "benchmark run",
            "answer": r.get("answer")}


def baseline_benchmark_average(cfg: Config, run_dir: Path = ROOT / "results" / "benchmark" / "latest") -> Optional[dict]:
    """Mean always-large cost and latency per query from the latest benchmark in the same mode."""
    import pandas as pd

    md, csv = run_dir / "summary.md", run_dir / "per_query.csv"
    if not (md.exists() and csv.exists()) or f"({cfg.mode} mode" not in md.read_text(encoding="utf-8")[:200]:
        return None
    df = pd.read_csv(csv, usecols=["system", "cost_usd", "latency_ms"])
    d = df[df["system"] == "always_large"]
    if d.empty:
        return None
    return {"cost_usd": float(d["cost_usd"].mean()), "latency_ms": float(d["latency_ms"].mean()),
            "source": "benchmark average", "answer": None}


def baseline_live(query: str, cfg: Config, components: dict) -> dict:
    """Actually run the large model on the query (costs one large-model call)."""
    from eval.baselines import build_systems

    r = build_systems(cfg, components, ["always_large"])["always_large"].run(query)
    return {"cost_usd": r["cost_usd"], "latency_ms": r["latency_ms"], "source": "measured live", "answer": r["answer"]}


def baseline_for(query: str, cfg: Config, components: Optional[dict] = None, live: bool = False,
                 cache_root: Path = ROOT / "results" / "cache") -> dict:
    """Always-large's cost and latency for this query: benchmark result, live measurement, benchmark average or estimate."""
    hit = baseline_cached(query, cfg, cache_root)
    if hit:
        return hit
    if live and components is not None:
        return baseline_live(query, cfg, components)
    return baseline_benchmark_average(cfg) or baseline_estimate(query, cfg)


@dataclass
class Ledger:
    """Session totals: what NeuroRoute spent vs what always-large would have spent on the same queries."""
    rows: list = field(default_factory=list)

    def add(self, query: str, result: dict, baseline: dict) -> dict:
        """Record one query's NeuroRoute and baseline numbers; returns the row."""
        row = {"query": query, "nr_cost": result["total_cost_usd"], "nr_ms": result["total_latency_ms"],
               "base_cost": baseline["cost_usd"], "base_ms": baseline["latency_ms"], "base_source": baseline["source"],
               "final_tier": result["final_tier"], "escalated": result["escalated"]}
        self.rows.append(row)
        return row

    @property
    def n(self) -> int:
        """Number of queries recorded."""
        return len(self.rows)

    def totals(self) -> dict:
        """Session totals and savings vs always-large."""
        nr_c = sum(r["nr_cost"] for r in self.rows)
        b_c = sum(r["base_cost"] for r in self.rows)
        nr_ms = sum(r["nr_ms"] for r in self.rows)
        b_ms = sum(r["base_ms"] for r in self.rows)
        return {"n": self.n, "nr_cost": nr_c, "base_cost": b_c, "nr_ms": nr_ms, "base_ms": b_ms,
                "saved_cost": b_c - nr_c, "saved_s": (b_ms - nr_ms) / 1000,
                "saved_cost_pct": 100 * (1 - nr_c / b_c) if b_c else 0.0,
                "saved_time_pct": 100 * (1 - nr_ms / b_ms) if b_ms else 0.0,
                "estimated": sum(r["base_source"] in ("estimate", "benchmark average") for r in self.rows)}

    def headline(self) -> str:
        """'Saved $X and Y seconds vs always-large' (or 'Spent ... more' when routing cost more)."""
        t = self.totals()
        if not t["n"]:
            return "Run a query to start the meter"
        cost = (f"Saved {fmt_usd(t['saved_cost'])}" if t["saved_cost"] >= 0 else f"Spent {fmt_usd(-t['saved_cost'])} more")
        time_ = (f"{t['saved_s']:.1f} seconds" if t["saved_s"] >= 0 else f"{-t['saved_s']:.1f} seconds slower")
        joiner = " and " if t["saved_s"] >= 0 else ", "
        return f"{cost}{joiner}{time_} vs always-large"
