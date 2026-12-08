"""NeuroRoute live demo (Streamlit), built for a projector: large type, high contrast, one click per example.

    streamlit run app.py

Tabs
    Live Router   six one-click examples (one per routing path) or your own question + optional image, a budget
                  cap → the execution graph (Graphviz) drawn live as it runs, nodes coloured by status (pending,
                  running, done, escalated), a red ESCALATED and an amber NEEDS HUMAN REVIEW banner with plain-English
                  reasons, the confidence gauge with signal bars, a per-node model / latency / cost table, and
                  running totals: "Saved $X and Y seconds vs always-large"
    Benchmark     results/summary.csv (eval/run_benchmark.py) with the targets, and every chart PNG
    Logs          every logged query, the thresholds the optimizer has learned, and the configuration in force

Demo mode (sidebar, on by default): each query gets a deadline; if the live run fails, times out or is rate-limited
and the query is one of the demo examples, the answer recorded on an earlier clean run is shown instead, under a
REPLAY banner with its recording time. Clean live runs of demo queries are recorded automatically (and by
scripts/health_check.py). Rate limits are also handled below the app: a 429 moves calls to the other provider
(config.FailoverConfig), shown as a FALLBACK notice. "Rehearse a failure" simulates outages to practise all of it.

The always-large baseline for each query is, in order: that query's result from a benchmark run (same config),
a live large-model call made in parallel with NeuroRoute (sidebar switch, on by default), the latest benchmark's
average, or a planning estimate. The meter says which source each number came from.
"""
from __future__ import annotations

import io
import os
import queue
import re
import tempfile
import threading
import time
from typing import Any, Callable, Optional, Union
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st

from components import build_components
from components import providers
from config import ROOT, SIMULATED_LABEL, Config, llm_provider_mode, load_config
from logger import RunLogger
from pipeline import NeuroRoute
from router.optimizer import ThresholdOptimizer
from ui.demo import (DemoCache, age_text, api_failure, recorded_text, clean_for_recording, demo_example, fallbacks_used,
                     caps_by_design, network_ok,
                     run_with_deadline)
from ui import theme
from ui.brand import header_mark  # noqa: E402
from ui.errors import friendly_failure, is_provider_failure, log_error  # noqa: E402
from validation import validate_image, validate_query  # noqa: E402
from ui.view import (EXAMPLES, MORE_EXAMPLES, example_card_html, landing_intro_html, route_preview_html, badge, banner, state_icon, cache_hit_html, claims_html, TIER_LABEL, LiveRun, Ledger, baseline_for, esc, escalate_bar_html, escalation_html, flow_steps, node_states, review_html, status_legend_html, step_dots, fmt_ms,
                     fmt_usd, confidence_html, node_cards, node_table_html, signals_html)

_FAVICON = ROOT / "docs" / "assets" / "neuroroute-favicon-32.png"      # scripts/brand/make_assets.py
st.set_page_config(page_title="NeuroRoute", page_icon=str(_FAVICON) if _FAVICON.exists() else "✦", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------- styling: one block, from ui/theme.py + ui/styles.css
st.markdown(f"<style>{theme.css()}</style>", unsafe_allow_html=True)
try:                                        # accessible names for Streamlit's own controls (ui/a11y.js)
    import streamlit.components.v1 as _components

    _components.html(f"<script>{(ROOT / 'ui' / 'a11y.js').read_text(encoding='utf-8')}</script>", height=0,
                     tab_index=-1)
except Exception:  # noqa: BLE001 - names are an enhancement; never break the page over them
    pass


def sim_tag(on: bool) -> str:
    """Red SIMULATED tag HTML when ``on``, else an empty string."""
    return f' {badge("simulated", SIMULATED_LABEL)}' if on else ""


def header() -> None:
    """The page header: name, one-line tagline and a badge with the current provider mode (SIMULATED or LIVE)."""
    if mode == "mock":
        mode_badge = badge("simulated", f"{SIMULATED_LABEL} MODE")
        note = "mock provider: answers, costs and latencies are simulated, no API calls"
    else:
        mode_badge = badge("done", "LIVE", icon="dot")
        note = "live provider: real Groq and Gemini API calls"
    if ss.get("_sim", "none") != "none":
        note += f" · rehearsing: {esc(ss['_sim'])}"
    if mode == "mock":                         # always on screen while mock mode is on, however far you scroll
        html(f'<div class="nr-sim-fixed" role="status" aria-label="Simulated mode: mock models, no API calls">'
             f'{badge("simulated", SIMULATED_LABEL)}</div>')
    html(f'<header class="nr-header"><div class="nr-brand"><h1>{header_mark(theme.px(theme.SIZE["logo"]))}NeuroRoute</h1>'
         f'<span class="nr-tagline">The cheapest path to a confident answer, escalating only when it has to</span></div>'
         f'<div class="nr-mode" title="{esc(note)}">{mode_badge}<span class="nr-mode-note">{note}</span></div></header>')


def html(s: str) -> None:
    """Render raw HTML through st.markdown."""
    st.markdown(s, unsafe_allow_html=True)


def wide(fn: Callable[..., Any], *a: Any, **k: Any) -> Any:
    """Full-width element on both old (use_container_width) and new (width="stretch") Streamlit."""
    try:
        return fn(*a, width="stretch", **k)
    except Exception:  # noqa: BLE001 - older versions: no width arg (TypeError) or integer-only width (API error)
        return fn(*a, use_container_width=True, **k)


CONFIG_ENV = sorted(set(re.findall(r'_env\("([A-Z0-9_]+)"', (ROOT / "config.py").read_text(encoding="utf-8"))))


def settings_key() -> tuple:
    """Every environment setting config.py reads: the shared system is rebuilt when one of them changes (a session
    pointed at another log or results folder must never get a config cached for different settings)."""
    return tuple((k, os.environ.get(k)) for k in CONFIG_ENV)


@st.cache_resource(show_spinner="Loading models and documents…")
def system_for(mode: str, settings: tuple = ()) -> tuple[Config, dict]:
    """Config and components are shared by every viewer (they're stateless), per mode and settings."""
    cfg = load_config(mode)
    return cfg, build_components(cfg)


BUDGET_USD_STEPS = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025]


def fresh_pipeline(cfg: Config, comps: dict) -> NeuroRoute:
    """A new NeuroRoute per query (cheap: components are shared). Its executor keeps per-run state, so a run
    abandoned at the demo deadline can never disturb the next query, or another viewer's."""
    return NeuroRoute(cfg, comps)


# ----------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("ledger", Ledger())
ss.setdefault("query", EXAMPLES[0]["query"])
ss.setdefault("example_image", None)
ss.setdefault("run_now", False)
ss.setdefault("last", None)
ss.setdefault("cap_on", False)
ss.setdefault("cap_usd", 0.002)
ss.setdefault("cap_s", 5.0)


def use_example(ex: dict) -> None:
    """Button callback: load a demo example into the query box (and its image), set the budget cap to the example's
    own (the budget-limited card turns it on; every other card turns it off), and run it on the next rerun."""
    ss["query"] = ex["query"]
    ss["example_image"] = ex.get("image")
    caps = ex.get("caps") or {}
    ss["cap_on"] = bool(caps)
    if "max_cost_usd" in caps:
        ss["cap_usd"] = caps["max_cost_usd"]
    if "max_latency_ms" in caps:
        ss["cap_s"] = caps["max_latency_ms"] / 1000
    ss["run_now"] = True


def reset_meter() -> None:
    """Button callback: reset the session: the savings meter and its counters, the last result, the question, the
    example image, the budget cap and any input message. Models and the retriever stay loaded (cache_resource)."""
    ss["ledger"] = Ledger()
    ss["last"] = None
    ss["query"] = EXAMPLES[0]["query"]
    ss["example_image"] = None
    ss["cap_on"] = False
    for k in ("input_error", "run_now", "error_ref"):
        ss.pop(k, None)


def retry_last() -> None:
    """Button callback: run the question that failed again."""
    last = ss.get("last") or {}
    ss["query"] = last.get("query") or ss.get("query", "")
    ss["example_image"] = last.get("image")
    ss["run_now"] = True


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    html('<div class="nr-side-h">Provider</div>')
    base = load_config()
    has_keys = bool(base.groq_api_key or base.gemini_api_key)
    try:
        default_mode = llm_provider_mode(base.groq_api_key, base.gemini_api_key)
    except ValueError:
        default_mode = "live" if has_keys else "mock"
    mode = st.radio("Mode", ["live", "mock"], index=0 if default_mode == "live" else 1, horizontal=True,
                    format_func=lambda m: "mock (SIMULATED)" if m == "mock" else m,
                    help="live calls Groq and Gemini; mock (LLM_PROVIDER=mock) runs offline with simulated models")
    if mode == "live" and not has_keys:
        st.warning("Add GROQ_API_KEY and GEMINI_API_KEY to .env for live mode.")
    cfg, comps = system_for(mode, settings_key())
    demo_cache = DemoCache(cfg.demo.cache_dir)
    html('<div class="nr-side-h">Demo safety</div>')
    demo_mode = st.toggle("Demo mode", value=cfg.demo.enabled,
                          help="DEMO_MODE=1 turns this on at start. If the network or the live API fails, times out or "
                               "is rate-limited on a demo example, show the answer recorded on an earlier clean run "
                               "(labelled REPLAY, with a 'cached' badge).")
    deadline = st.slider("Live deadline (s)", 5, 60, int(cfg.demo.deadline_s), disabled=not demo_mode,
                         help="Demo mode stops waiting for the live answer after this long.")
    rec = demo_cache.status(mode)
    n_rec = sum(r["recorded"] for r in rec)
    newest = min((r["age_h"] for r in rec if r["recorded"]), default=None)
    st.caption(f"Recorded demo answers ({mode}): **{n_rec}/{len(rec)}**"
               + (f" · newest {age_text(newest)}" if n_rec else " · run `python scripts/health_check.py` to record"))
    sim = st.selectbox("Rehearse a failure", ["none", "Groq rate-limited", "Gemini rate-limited", "Groq down",
                                              "Both providers down", "Everything slow"],
                       help="Simulates the failure for every call in this app process, so you can practise the "
                            "fallbacks. Set back to 'none' before the real demo.")
    html('<div class="nr-side-h">Routing</div>')
    use_cache = st.toggle("Semantic cache", value=cfg.semantic_cache.enabled,
                          help=f"Answer a near-identical earlier question (similarity ≥ {cfg.semantic_cache.similarity:g}, "
                               "same numbers and key words, low risk) from the cache at $0. High-risk questions are "
                               "never cached.")
    if ss.get("_sim") != sim:              # changing the rehearsal clears cool-downs from the previous one
        providers.reset_health()
    ss["_sim"] = sim
    for p in ("groq", "gemini"):
        providers.simulate(p, None)
    for p, m in {"Groq rate-limited": [("groq", "rate_limit")], "Gemini rate-limited": [("gemini", "rate_limit")],
                 "Groq down": [("groq", "down")], "Both providers down": [("groq", "down"), ("gemini", "down")],
                 "Everything slow": [("groq", "slow"), ("gemini", "slow")]}.get(sim, []):
        providers.simulate(p, m)
    hc = ROOT / "results" / "healthcheck.json"
    if hc.exists():
        try:
            import json as _json
            from datetime import datetime as _dt

            h = _json.loads(hc.read_text(encoding="utf-8"))
            age = (_dt.now().astimezone() - _dt.strptime(h["at"], "%Y-%m-%dT%H:%M:%S%z")).total_seconds() / 3600
            icon = {"READY": "✅", "READY WITH WARNINGS": "⚠️"}.get(h["verdict"], "❌")
            st.caption(f"Health check ({h['mode']}): {icon} **{h['verdict']}** · {age_text(age)}")
        except (ValueError, KeyError, OSError):
            pass
    else:
        st.caption("Health check: not run yet (make healthcheck)")
    cool = {p: providers.cooling_down(p) for p in ("groq", "gemini")}
    if sim != "none":
        st.warning(f"Simulating: {sim}")
    if any(cool.values()):
        st.caption("Cooling down: " + ", ".join(f"{p} {s:.0f}s" for p, s in cool.items() if s))
    measure = st.checkbox("Measure always-large live", value=True,
                          help="Runs the large model on each query in parallel with NeuroRoute, so the savings meter "
                               "compares real numbers (one extra large-model call per query). Off: uses the benchmark "
                               "result for that query, the benchmark average, or a planning estimate.")
    html('<div class="nr-side-h">Savings meter</div>')
    st.button("Reset session", on_click=reset_meter, help="Clear the savings meter, its counters and the last result")
    html('<div class="nr-side-h">Status</div>')
    st.caption(f"thresholds · low {cfg.thresholds.accept['low']:.2f} · medium {cfg.thresholds.accept['medium']:.2f} "
               f"· high {cfg.thresholds.accept['high']:.2f}")
    st.caption(f"OCR {'on' if comps.get('vision') and cfg.graph.vision_available else 'off (install tesseract)'} · "
               f"retrieval: {comps['rag'].index.backend}")


# ----------------------------------------------------------------- live demo
def pct(v: float, good: str, bad: str) -> str:
    """Signed percentage in words: '12% cheaper' for positive ``v``, '12% more expensive' (``bad``) for negative."""
    return f"{v:.0f}% {good}" if v >= 0 else f"{-v:.0f}% {bad}"


def metric_card(key: str, value: str, sub: str, state: str = "", icon: str = "") -> str:
    """One big metric card: label, value (monospace), one line of context; ``state`` gives it a state accent."""
    cls = f" nr-st-{state}" if state else ""
    ic = state_icon(state or "highlight", icon or None) + " " if state else ""
    return (f'<div class="nr-metric{cls}"><div class="k">{ic}{key}</div><div class="v nr-num">{value}</div>'
            f'<div class="s">{sub}</div></div>')


def meter_html(ledger: Ledger) -> str:
    """The cost meter: three big metric cards (Cost, Latency, Saved vs always-large) for the session so far. The
    Saved card takes the tom-thumb "cost saved" accent when routing was cheaper, and the notice state when it cost
    more."""
    t = ledger.totals()
    sim = f" · {SIMULATED_LABEL}" if mode == "mock" else ""
    if not t["n"]:
        return ('<div class="nr-meter">'
                + metric_card("Cost", "—", "per session, vs always-large")
                + metric_card("Latency", "—", "summed over queries")
                + metric_card(f"Saved vs always-large{sim}", "—", "Run a query to start the meter: every query is "
                              "compared with sending it straight to the large model")
                + "</div>")
    est = f" · {t['estimated']} baseline(s) estimated" if t["estimated"] else ""
    replays = sum("(replay)" in r["base_source"] for r in ledger.rows)
    est += f" · {replays} replayed" if replays else ""
    n_txt = f'{t["n"]} quer{"y" if t["n"] == 1 else "ies"}'
    escalated = sum(r["escalated"] for r in ledger.rows)
    saved = t["saved_cost"] >= 0
    d_s = t["saved_s"]
    saved_v = fmt_usd(abs(t["saved_cost"]))
    return ('<div class="nr-meter">'
            + metric_card("Cost", fmt_usd(t["nr_cost"]),
                          f'{n_txt} · {escalated} escalated · always-large <span class="nr-num">'
                          f'{fmt_usd(t["base_cost"])}</span>')
            + metric_card("Latency", f'{t["nr_ms"] / 1000:.1f} s',
                          f'always-large <span class="nr-num">{t["base_ms"] / 1000:.1f} s</span> · '
                          f'{abs(d_s):.1f} s {"faster" if d_s >= 0 else "slower"}')
            + metric_card(("Saved vs always-large" if saved else "Spent more vs always-large") + sim, saved_v,
                          f'{pct(t["saved_cost_pct"], "cheaper", "more expensive")} than always-large over '
                          f'{n_txt}{esc(est)}',
                          state="saved" if saved else "notice", icon="" if saved else "up")
            + "</div>")


def cards_html(cards: list[dict]) -> str:
    """Per-node cards (component, model, output snippet, latency, cost, status) as an HTML grid."""
    out = ['<div class="nr-cards">']
    for c in cards:
        st_ = {"ok": "done", "reused": "reused", "skipped": "pending", "error": "error"}.get(c["status"], "pending")
        stl = {"ok": "ran", "reused": "reused (free)", "skipped": "skipped", "error": "error"}.get(c["status"], c["status"])
        step_label = f"step {c['step'] + 1} · {stl}"
        out.append(f'<div class="nr-card {c["status"]}" style="border-left-color:{c["color"]}">'
                   f'<div class="h"><span class="c">{esc(c["component"])}</span>'
                   f'{badge(st_, step_label)}</div>'
                   f'<div class="m">{esc(c["model"])}</div><div class="o">{esc(c["output"])}</div>'
                   f'<div class="n"><span><small>latency</small>{c["latency"]}</span>'
                   f'<span><small>cost</small>{c["cost"]}</span></div></div>')
    out.append("</div>")
    return "".join(out)


def saved_image(upload: Any) -> str:
    """Write an uploaded image to a temp file (named by content hash) and return its path."""
    d = Path(tempfile.gettempdir()) / "neuroroute_uploads"
    d.mkdir(exist_ok=True)
    p = d / f"{abs(hash(upload.getvalue()))}{Path(upload.name).suffix or '.png'}"
    if not p.exists():
        p.write_bytes(upload.getvalue())
    return str(p)


def draw_steps(steps: list, category: str = "") -> None:
    """One graph chart per step, with a red ESCALATE bar (plain-English reason) between consecutive steps."""
    for dot, up in steps:
        st.graphviz_chart(dot)              # natural size (fontsize 18), shrunk only if wider than the panel
        if up:
            html(escalate_bar_html(up, category))


def run_watched(query: str, image: str | None, caps: dict, limit: float | None, box: Any) -> tuple[Any, str | None]:
    """Run NeuroRoute on a worker thread and redraw the execution graph in ``box`` from its progress events, so nodes
    go pending → running → done / escalated on screen. Simulated runs finish instantly, so their events are replayed
    at a fraction of their simulated latency (config.DemoConfig.animate_*); live runs are drawn as they happen.
    Returns (result dict, None) or (None, why) on an error or when the demo deadline passes."""
    events: queue.Queue = queue.Queue()
    out: dict = {}
    pipe = fresh_pipeline(cfg, comps).watch(events.put)

    def work() -> None:
        try:
            out["value"] = pipe.run(query, image_path=image, use_semantic_cache=use_cache, **caps).to_dict()
        except Exception as e:  # noqa: BLE001 - logged with its traceback, shown as one plain sentence
            out["error"] = f"{type(e).__name__}: {e}"
            out["ref"] = log_error(cfg.ui.error_log, "pipeline.run", e, query=query, mode=mode, caps=caps)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    live = LiveRun(simulated=mode == "mock")
    d = cfg.demo
    pace = d.animate and mode == "mock"
    spent, t0 = 0.0, time.monotonic()

    def draw() -> None:
        with box.container():
            html(live.stages())                          # spinner + which stage is running
            if live.graphs:
                draw_steps(live.steps())
                html(status_legend_html(live.present()))

    live.apply({"type": "stage", "stage": "estimating"})
    draw()

    while True:
        if limit and time.monotonic() - t0 > limit:
            return None, f"timed out after {limit:.0f}s"
        try:
            e = events.get(timeout=0.1)
        except queue.Empty:
            if not th.is_alive() and events.empty():
                break
            continue
        if pace and e.get("type") == "stage" and e.get("stage") != live.stage:
            time.sleep(0.25)                              # simulated runs are instant: let each stage show briefly
            spent += 0.25
        if pace and e.get("type") == "node" and e.get("state") in ("done", "error"):
            wait = min(e.get("latency_ms", 0.0) / 1000 * d.animate_speed, d.animate_max_node_s, d.animate_max_s - spent)
            if wait > 0:                                  # the node shows as running for a moment, like a live call
                time.sleep(wait)
                spent += wait
        live.apply(e)
        if e.get("type") in ("attempt", "node", "decision", "stage"):
            draw()
    th.join(timeout=1)
    box.empty()                                           # the final graph is drawn with the results below
    if "error" in out:
        if not is_provider_failure(out["error"]):
            ss["error_ref"] = out.get("ref")
        return None, out["error"]
    return out.get("value"), None


def run_query(query: str, image: str | None, caps: dict, live_box: Any) -> None:
    """Run live (with a deadline in demo mode), drawing the graph as it runs. If it fails and this is a demo example
    with a recording, replay it."""
    limit = float(deadline) if demo_mode else float(cfg.ui.hard_timeout_s)   # every run has a deadline
    ex = demo_example(query, image)
    offline = None
    if demo_mode and ex and mode == "live":      # network gone: the recorded answer now, not after the deadline
        reachable, why = network_ok({cfg.spec(r).provider for r in ("small", "medium", "large", "verifier")},
                                    cfg.demo.probe_timeout_s)
        offline = None if reachable else why
    pool = ThreadPoolExecutor(max_workers=1)
    fut_base = pool.submit(baseline_for, query, cfg, comps, measure) if not offline else None
    res, err = (None, offline) if offline else run_watched(query, image, caps, limit, live_box)
    failure = err or api_failure(res)
    try:      # after a failure don't wait at all: a replay brings its own recorded baseline
        base = baseline_for(query, cfg, comps, live=False) if failure or fut_base is None else fut_base.result(timeout=limit)
    except Exception:  # noqa: BLE001 - the baseline must never block or break the demo
        base = baseline_for(query, cfg, comps, live=False)
    pool.shutdown(wait=False)
    replay = None
    if failure and demo_mode and ex:
        hit = demo_cache.load(query, image, mode)
        if hit:
            res, base = hit["result"], hit["baseline"]
            replay = {"reason": failure, "recorded_at": hit["recorded_at"]}
    if failure and replay is None:
        ss["last"] = {"query": query, "image": image, "error": failure, "partial": res,
                      "demo_example": bool(ex), "demo_mode": demo_mode, "ref": ss.pop("error_ref", None)}
        return
    if replay is None and ex and clean_for_recording(res, caps_by_design(ex, caps)):
        demo_cache.save(query, image, res, base, mode)      # keep the replay fresh after every clean live run
    ss["ledger"].add(query, res, {**base, "source": base["source"] + (" (replay)" if replay else "")})
    ss["last"] = {"query": query, "image": image, "result": res, "baseline": base, "replay": replay}


def num(s: str) -> str:
    """A number (cost, latency, count) in the monospace face."""
    return f'<span class="nr-num">{s}</span>'


def route_preview(query: str, has_image: bool, caps: dict) -> tuple[Optional[dict], Optional[dict]]:
    """(route without a cap, route under ``caps`` or None): planned without any model call (NeuroRoute.preview)."""
    if not query.strip():
        return None, None
    try:
        nr = fresh_pipeline(cfg, comps)
        free = nr.preview(query, has_image)
        return free, (nr.preview(query, has_image, **caps) if caps else None)
    except Exception:  # noqa: BLE001 - the label is a hint: never let it break the page
        return None, None


def example_buttons() -> None:
    """The six examples as compact buttons (in the Ask panel once a result is on screen; before that the landing
    cards on the right are the examples)."""
    html('<div class="nr-panel-sub">Try another example, or type your own question</div>')
    for i in range(0, 6, 2):
        cols = st.columns(2)
        for col, ex in zip(cols, EXAMPLES[i:i + 2]):
            wide(col.button, ex["label"], key=f"ex_{ex['label']}", on_click=use_example, args=(ex,), help=ex["path"])


def controls() -> tuple[bool, Optional[str], dict, Any]:
    """Left panel: the question, an optional image, the budget cap with its live route label, and the Route button.
    Returns (route now, image path or None, budget caps, the slot for the example buttons): the buttons are drawn
    after the run, once it is known whether a result is on screen."""
    html('<div class="nr-panel-h nr-ask">Ask</div>')
    examples_slot = st.container()
    st.text_area("Your question", key="query", height=theme.px(theme.SIZE["query_box"]), max_chars=cfg.ui.max_query_chars,
                 help=f"Plain text, up to {cfg.ui.max_query_chars:,} characters.")
    input_slot = st.empty()                    # a validation message, if the question can't be routed
    for ex in MORE_EXAMPLES:
        st.button(f"{ex['label']}: try the image path", key=f"ex_{ex['label']}", on_click=use_example, args=(ex,),
                  help=ex["path"], type="tertiary")
    has_example_image = bool(ss.get("example_image"))
    with st.expander("Image (optional)", expanded=has_example_image):
        up = st.file_uploader("Image (optional)", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
                              label_visibility="collapsed")
        image = saved_image(up) if up is not None else ss.get("example_image")
        if image and Path(image).exists():
            wide(st.image, image, caption=(f"Example receipt photo ({Path(image).name})" if up is None
                                           else f"Your image: {up.name}"))
            if up is None and st.button("Remove image"):
                ss["example_image"] = None
                st.rerun()
    image = image if image and Path(image).exists() else None
    if image and up is not None:
        problem = validate_image(image, cfg.ui.max_image_bytes)
        if problem:
            html(banner("notice", "Image not used", body=problem))
            image = None

    html('<div class="nr-label">Budget</div>')
    cap_on = st.toggle("Cap the budget", key="cap_on",
                       help="Pass max_cost_usd / max_latency_ms to neuroroute(). Before every attempt the next "
                            "tier's cost and latency are estimated from logged averages; if it doesn't fit, "
                            "NeuroRoute takes the most capable tier that does, or stops and says so.")
    cap_usd = st.select_slider("Max cost per query ($)", options=BUDGET_USD_STEPS, key="cap_usd",
                               format_func=lambda v: f"${v:g}", disabled=not cap_on)
    cap_s = st.slider("Max latency per query (s)", 0.5, 20.0, step=0.5, key="cap_s", disabled=not cap_on)
    caps = {"max_cost_usd": float(cap_usd), "max_latency_ms": float(cap_s) * 1000} if cap_on else {}
    free, capped = route_preview(ss["query"], bool(image), caps)
    if free:
        html(route_preview_html(free, capped, f"${cap_usd:g} · {cap_s:g} s" if cap_on else ""))
    go = wide(st.button, "Route it ✦", type="primary")
    return bool(go), image, caps, examples_slot, input_slot


def landing() -> None:
    """The right panel before any query: what NeuroRoute does in one sentence, the escalation ladder, and six
    one-click example cards, each tagged with the path it takes (a click runs it at once)."""
    html(landing_intro_html())
    for i in range(0, 6, 3):
        cols = st.columns(3)
        for col, ex in zip(cols, EXAMPLES[i:i + 3]):
            with col, st.container(key=f"card_{EXAMPLES.index(ex)}"):
                html(example_card_html(ex))
                st.button(ex["label"], key=f"ex_{ex['label']}", on_click=use_example, args=(ex,))


def live_router() -> None:
    """Render the Live Router tab: the savings strip, then two panels: left = question and controls, right = the
    live execution view (answer, banners, graph, confidence, claims, per-node cost and latency)."""
    meter = st.empty()                          # savings strip, filled after the query runs so it includes it
    left, right = st.columns([5, 7], gap="medium")
    with left:
        with st.container(border=True):
            go, image, caps, examples_slot, input_slot = controls()
    with right:
        panel = st.container(border=True)
        with panel:
            head = st.empty()
            live_box = st.empty()               # the execution graph, drawn live while the query runs
    running = bool(go or ss.pop("run_now", False))
    query = ""
    if running:                                 # validate before anything runs: empty, too long, not text
        query, problem = validate_query(ss.get("query"), cfg.ui.max_query_chars)
        if problem:
            running = False
            input_slot.markdown(banner("notice", "Can't route that yet", body=problem, icon="warning"),
                                unsafe_allow_html=True)
    if running or ss.get("last"):
        head.markdown('<div class="nr-panel-h">Live execution</div>', unsafe_allow_html=True)
    if running:
        run_query(query, image, caps, live_box)
    if ss["ledger"].n:                          # the meter appears with the first result (the landing stays clean)
        with meter.container():
            html(meter_html(ss["ledger"]))
            st.button("↺ Reset session", key="reset_session", on_click=reset_meter, type="tertiary",
                      help="Clear the savings meter, its counters and the last result (models stay loaded)")
    if ss.get("last"):
        with examples_slot:
            example_buttons()
    with panel:
        if ss.get("last"):
            show_result()
        else:
            landing()


def show_result() -> None:
    """The right panel's content after a run: answer, banners, comparison, graph, confidence, claims, node table."""
    last = ss["last"]
    if last.get("error"):
        provider = is_provider_failure(last["error"])
        hint = ("No cached answer for this example yet: run `python scripts/health_check.py` while the API "
                "works, and demo mode will fall back to it." if last["demo_example"] and last["demo_mode"] else
                "Demo mode falls back to cached answers for the example queries only." if last["demo_mode"] else
                "Turn on demo mode to fall back to cached answers for the example queries.")
        ref = last.get("ref")
        html(banner("error", "Live API unavailable: provider unavailable, no fallback answered" if provider
                    else "Something went wrong", path=friendly_failure(last["error"]),
                    body=(hint if provider else "Nothing was lost: try again, or pick another example.")
                    + (f" The details were saved to the error log (reference {ref})." if ref else "")))
        st.button("↻ Retry", key="retry_query", on_click=retry_last, type="primary")
        return
    r, b = last["result"], last["baseline"]
    if last.get("replay"):
        rp = last["replay"]
        html(banner("notice", "REPLAY: provider unavailable, using the cached answer", icon="reuse",
                    path=f"{friendly_failure(rp['reason'])} This is the run recorded at "
                         f"{recorded_text(rp['recorded_at'])}.",
                    body="Everything below (graph, confidence, costs) is from that recorded run."))
    fbs = fallbacks_used(r)
    if fbs:
        html(banner("notice", f"FALLBACK: provider unavailable, using the fallback provider for {len(fbs)} call(s)",
                    items=list(fbs[:4])))
    status = {"answered": badge("done", "verified: confident"),
              "low_confidence": badge("escalated", "below threshold: best answer so far"),
              "needs_human_review": badge("review", "not final: needs human review"),
              "budget_limited": badge("notice", "budget limited: best answer the cap allowed", icon="ban"),
              "budget_exhausted": badge("notice", "budget exhausted: best answer so far", icon="ban"),
              "failed": badge("error", "no answer")}.get(r["status"], esc(r["status"]))
    if r.get("cache_hit"):
        status = badge("saved", "cost saved: from the cache")
    simulated = bool(r.get("simulated")) or mode == "mock"
    review = r.get("review")
    html(cache_hit_html(r))                    # answered from the semantic cache: say so, before the answer
    if review:                                 # the human-review exit: before the answer
        html(review_html(r))
    if r.get("budget_limited"):                # the caller's cap changed what ran: say what, before the answer
        cap = r.get("budget", {})
        lim = " and ".join(x for x in (f"${cap['cap_cost_usd']:g}" if cap.get("cap_cost_usd") is not None else "",
                                      f"{cap['cap_latency_ms'] / 1000:g} s" if cap.get("cap_latency_ms") is not None
                                      else "") if x)
        html(banner("notice", f"BUDGET LIMITED{' (cap ' + lim + ')' if lim else ''}", icon="ban",
                    items=list(r.get("budget_notes", []))))
    label = "Best answer, not final" if review else "Answer"
    cached = f' {badge("reused", "cached", icon="reuse")}' if last.get("replay") else ""   # served from the demo cache
    html(f'<div class="nr-answer"><div class="k">{label}{sim_tag(simulated)}{cached}</div><div class="v">{esc(r["answer"] or "—")}</div>'
         f'<div class="s">{status} · final path: <b>{esc(TIER_LABEL.get(r["final_tier"], r["final_tier"]))}</b> · '
         f'risk: <b>{esc(r["risk_tier"])}</b>{" (" + esc(r["risk_category"]) + ")" if r["risk_category"] != "none" else ""}'
         f'{" " + badge("high_risk") if r["risk_tier"] == "high" else ""}'
         f' · {num(fmt_usd(r["total_cost_usd"]))} · {num(fmt_ms(r["total_latency_ms"]))}</div></div>')
    html(escalation_html(r))
    d_cost, d_ms = b["cost_usd"] - r["total_cost_usd"], b["latency_ms"] - r["total_latency_ms"]
    html(f'<div class="nr-cmp">{sim_tag(simulated)} This query vs always-large ({esc(b["source"])}): '
         f'<b>{num(fmt_usd(r["total_cost_usd"]))}</b> vs {num(fmt_usd(b["cost_usd"]))} · '
         f'<b>{num(fmt_ms(r["total_latency_ms"]))}</b> vs {num(fmt_ms(b["latency_ms"]))} → '
         f'<b>{"saved" if d_cost >= 0 else "spent"} {num(fmt_usd(abs(d_cost)))}</b>, '
         f'<b>{num(f"{abs(d_ms) / 1000:.1f} s")} {"faster" if d_ms >= 0 else "slower"}</b>'
         + (f' · always-large said: “{esc(b["answer"][:80])}”' if b.get("answer") else "") + "</div>")
    if r.get("cache_hit"):                     # nothing ran: no graph, gauge or node table to show
        st.caption("No execution graph: the answer came from the semantic cache. Turn the cache off in the sidebar "
                   "to route this question again.")
        return

    st.subheader("Execution graph")
    view = st.radio("View", ["Graph", "Step list"], horizontal=True, label_visibility="collapsed")
    if view == "Graph":
        draw_steps(step_dots({**r, "simulated": simulated}), r.get("risk_category", ""))
        html('<p class="nr-sr-only">The execution graph as text: ' + " ".join(
            f'Step {s["step"]}, {esc(s["tier"])}: {esc(s["signature"])}, confidence {s["confidence"]}, '
            f'{s["cost"]}, {s["latency"]}.' for s in flow_steps(r)) + "</p>")
        html(status_legend_html(set(node_states(r).values())))
    else:
        html('<div class="nr-flow">' + "<br/>".join(
            f'<b>Step {s["step"]}</b> {esc(s["tier"])}: {esc(s["signature"])} · confidence {s["confidence"]} · '
            f'{s["cost"]} · {s["latency"]}' for s in flow_steps(r)) + "</div>")
    st.subheader("Confidence")
    cd = r.get("confidence_detail") or {}
    html(confidence_html(r["confidence"], r["threshold"]) + signals_html(cd))
    if cd.get("claims"):                       # RAG answers: every claim and the source sentence it rests on
        st.subheader("Claims")
        html(claims_html(cd))

    st.subheader("Cost and latency per node")
    html(node_table_html(r))
    with st.expander("What each node produced"):
        html(cards_html(node_cards(r)))

    with st.expander("Full trace and JSON"):
        wide(st.dataframe, pd.DataFrame([{"step": t["step"] + 1, "node": t["node_id"], "component": t["component"],
                                           "status": t["status"], "output": t["answer"][:120],
                                           "ms": round(t["latency_ms"]), "$": t["cost_usd"],
                                           "cum $": t["cumulative_cost_usd"], "note": t["error"] or t["skip_reason"]}
                                          for t in r["trace"]]), hide_index=True)
        st.json({k: v for k, v in r.items() if k not in ("trace",)}, expanded=False)


# ----------------------------------------------------------------- benchmark
BENCH_COLS = [  # (summary.csv column, header, formatter): any column missing from an older summary is left out
    ("accuracy", "Accuracy", "{:.1%}".format), ("acc_easy", "Easy", "{:.0%}".format),
    ("acc_moderate", "Moderate", "{:.0%}".format), ("acc_high_risk", "High-risk", "{:.0%}".format),
    ("cost_per_1k_usd", "Cost / 1k", lambda v: f"${v:,.3f}"), ("avg_latency_ms", "Avg latency", fmt_ms),
    ("p95_latency_ms", "p95 latency", fmt_ms), ("escalation_rate", "Escalation", "{:.0%}".format),
    ("router_overhead_cost_pct", "Router overhead (cost)", "{:.1f}%".format),
    ("router_overhead_latency_pct", "Router overhead (latency)", "{:.1f}%".format),
    ("misroute_rate", "Misroute", "{:.1%}".format), ("needs_review", "Human review", "{:.0f}".format),
    ("review_truly_wrong", "Review: truly wrong", "{:.0f}".format),
    ("review_wrongly_flagged", "Review: wrongly flagged", "{:.0f}".format)]
# a text alternative for each chart (shown as its caption; ui/a11y.js copies it into the image's alt text)
CHART_ALT = {
    "pareto.png": "Cost vs accuracy: average cost per 1,000 queries (log scale) against accuracy for each system, "
                  "with the Pareto frontier and the target zone; the summary table above lists the same numbers.",
    "latency_tier.png": "Latency per tier: each system's mean latency on easy, moderate and high-risk questions, "
                        "one row per system.",
    "calibration.png": "Calibration: NeuroRoute's reported confidence in 10 bins against how often it was right, "
                       "with the number of answers in each bin.",
    "ablation.png": "Ablation: accuracy, high-risk accuracy and cost per 1,000 queries for full NeuroRoute and with "
                    "each stage switched off.",
    "thresholds.png": "Acceptance thresholds per risk tier after each optimizer update, with the unnecessary "
                      "escalations and confident-wrong answers behind each move.",
    "adaptive_vs_static.png": "Adaptive vs static thresholds: cumulative cost, rolling accuracy, thresholds over time "
                              "and cost at equal accuracy.",
    "bandit_regret.png": "Bandit regret: cumulative regret per routing policy over 2,000 queries; lower is better.",
}
CHART_NAMES = {"pareto.png": "Cost vs accuracy", "latency_tier.png": "Latency per tier",
               "calibration.png": "Calibration", "ablation.png": "Ablation", "thresholds.png": "Thresholds over time",
               "adaptive_vs_static.png": "Adaptive vs static", "bandit_regret.png": "Bandit regret"}


def safely(page: Callable[[], None], name: str) -> None:
    """Render one tab; if it fails, log the traceback (config.UIConfig.error_log) and show a friendly message with
    the log reference and a Retry button inside that tab. The rest of the app keeps working: no traceback on screen."""
    try:
        page()
    except Exception as e:  # noqa: BLE001 - one broken file or bug must not take the whole dashboard down
        ref = log_error(cfg.ui.error_log, f"{name} tab", e, query=ss.get("query", ""), mode=mode)
        html(banner("error", f"The {name} tab hit a problem",
                    path="Something went wrong while drawing this tab. The rest of the dashboard still works.",
                    body=f"The details were saved to the error log (reference {ref}). Try again; if it keeps "
                         "happening, send that reference along."))
        st.button("↻ Retry", key=f"retry_tab_{name}", type="primary")      # a click reruns the page


# ----------------------------------------------------------------- cached reads (st.cache_data)
# Streamlit renders every tab on every rerun, so the Benchmark and Logs tabs would re-read their files (and redraw
# the thresholds chart) on every click anywhere. Each read is cached under the file's modification time and size:
# it is redone only when the file changes.
def stamp(path: Union[str, Path]) -> tuple:
    """(mtime_ns, size) of a file, or (0, 0) when it is missing: the cache key that changes with the file."""
    try:
        s = Path(path).stat()
        return s.st_mtime_ns, s.st_size
    except OSError:
        return 0, 0


@st.cache_data(show_spinner=False, max_entries=16)
def read_csv_cached(path: str, version: tuple) -> pd.DataFrame:
    """A CSV, read once per version of the file."""
    return pd.read_csv(path)


@st.cache_data(show_spinner=False, max_entries=16)
def read_text_cached(path: str, version: tuple) -> str:
    """A text file, read once per version of the file ('' when missing)."""
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.exists() else ""


@st.cache_data(show_spinner=False, max_entries=4)
def runs_frame_cached(path: str, version: tuple) -> tuple[pd.DataFrame, int]:
    """The run log as a frame, and how many lines could not be read: parsed once per version of the log."""
    log = RunLogger(path)
    return log.dataframe(), log.skipped_lines


@st.cache_data(show_spinner=False, max_entries=4)
def thresholds_png_cached(path: str, version: tuple) -> Optional[bytes]:
    """The learned-thresholds chart as PNG bytes, drawn once per version of the optimizer history (None if empty)."""
    hist = ThresholdOptimizer(cfg).history()
    if not len(hist):
        return None
    from eval.plots import plot_thresholds

    with tempfile.TemporaryDirectory() as tmp:    # per draw: no shared /tmp file between users or viewers
        return fit_width(plot_thresholds(hist, Path(tmp) / "thresholds.png"))


CHART_DISPLAY_WIDTH = 1460      # Streamlit's maximum image width: wider images are resized on every rerun


def fit_width(path: Union[str, Path]) -> bytes:
    """A PNG's bytes at most CHART_DISPLAY_WIDTH wide (resized once here, so Streamlit passes it through as is)."""
    from PIL import Image

    with Image.open(path) as im:
        if im.width <= CHART_DISPLAY_WIDTH:
            return Path(path).read_bytes()
        im = im.convert("RGB").resize((CHART_DISPLAY_WIDTH, round(im.height * CHART_DISPLAY_WIDTH / im.width)),
                                      Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=24)
def chart_bytes_cached(path: str, version: tuple) -> bytes:
    """A chart PNG fitted to the display width, made once per version of the file: Streamlit would otherwise resize
    and re-encode every full-resolution chart on every rerun (half a second per click)."""
    return fit_width(path)


def shown_dir(p: Path) -> str:
    """A folder as shown on screen: relative to the project when inside it, so no local path appears in the UI."""
    try:
        return str(Path(p).resolve().relative_to(ROOT)) or "."
    except ValueError:
        return Path(p).name or str(p)


def benchmark_files() -> tuple[Optional[Path], list]:
    """(summary.csv to show or None, chart PNGs in display order) from config.results_dir."""
    res = Path(cfg.results_dir)
    summary = next((p for p in (res / "summary.csv", res / "benchmark" / "latest" / "summary.csv") if p.exists()), None)
    found = {p.name: p for d in (res / "benchmark" / "latest" / "plots", res) if d.exists() for p in d.glob("*.png")}
    order = list(CHART_NAMES)
    pngs = sorted(found.values(), key=lambda p: (p.name not in CHART_NAMES,
                                                 order.index(p.name) if p.name in CHART_NAMES else 0, p.name))
    return summary, pngs


def benchmark_page() -> None:
    """Render the Benchmark tab: results/summary.csv (the headline claim, targets vs always-large, every system) and
    every chart PNG. Works with partial results: missing columns and files are skipped, never fatal."""
    summary, pngs = benchmark_files()
    if summary is None:
        st.info("No benchmark yet. Run:\n\n```\npython eval/run_benchmark.py --split test --plots\n```")
    else:
        s = read_csv_cached(str(summary), stamp(summary)).copy()
        if "system" not in s.columns:
            st.warning(f"`{summary.name}` has no 'system' column, so it can't be shown. Rerun the benchmark.")
            s = None
        else:
            s = s.set_index("system")
    if summary is not None and s is not None:
        run = summary.parent
        md = read_text_cached(str(run / "summary.md"), stamp(run / "summary.md"))
        sim = "simulated" in s and s["simulated"].astype(str).str.lower().eq("true").any()
        if "(mock mode" in md[:300] or sim:
            html(banner("simulated", f"{SIMULATED_LABEL} RESULTS",
                        body="This benchmark ran with LLM_PROVIDER=mock: simulated models, not real API results. "
                             "Run it with API keys for real numbers."))
        split = str(s["split"].iloc[0]) if "split" in s else "?"
        st.caption(f"`{summary.name}` in `{shown_dir(summary.parent)}` · {split} split"
                   + (" (held out: thresholds tuned on dev only)" if split == "test" else ""))
        need = {"accuracy", "avg_cost_usd", "avg_latency_ms"}
        if {"neuroroute", "kitchen_sink"} <= set(s.index) and need <= set(s.columns) and split == "test":
            n, k = s.loc["neuroroute"], s.loc["kitchen_sink"]
            html(f'<div class="nr-cmp"><b>{n["accuracy"] / k["accuracy"]:.0%} of fixed-pipeline accuracy at '
                 f'{n["avg_cost_usd"] / k["avg_cost_usd"]:.0%} of the cost, '
                 f'{k["avg_latency_ms"] / n["avg_latency_ms"]:.1f}× lower average latency, on a held-out test set.</b> '
                 '<span class="nr-muted">(fixed pipeline = the kitchen sink)</span></div>')
        tgt = ["accuracy_vs_large_pct", "cost_reduction_vs_large_pct", "latency_reduction_vs_large_pct"]
        if "neuroroute" in s.index and set(tgt) <= set(s.columns):
            n = s.loc["neuroroute"]
            k = st.columns(3)
            k[0].metric("Accuracy vs always-large", f"{n[tgt[0]]:.0f}%",
                        "target ≥ 95% ✓" if n[tgt[0]] >= 95 else "target ≥ 95% ✗", delta_color="off")
            k[1].metric("Cost reduction", f"{n[tgt[1]]:.0f}%",
                        "target ≥ 50% ✓" if n[tgt[1]] >= 50 else "target ≥ 50% ✗", delta_color="off")
            k[2].metric("Latency reduction", f"{n[tgt[2]]:.0f}%",
                        "target > 0% ✓" if n[tgt[2]] > 0 else "target > 0% ✗", delta_color="off")
        cols = [(c, h, f) for c, h, f in BENCH_COLS if c in s.columns]
        show = pd.DataFrame({h: s[c].map(lambda v, f=f: "—" if pd.isna(v) else f(v)) for c, h, f in cols},
                            index=s.index)
        show.index.name = "System"
        wide(st.dataframe, show)
        st.caption("Misroute = hard queries answered on the cheap path and wrong. Router overhead = the estimator's "
                   "share of cost and latency. Human review = answers held back for a person. Monthly savings at your own "
                   "query mix: `python scripts/projection.py`.")
        per_query = run / "per_query.csv"
        if per_query.exists():
            with st.expander("Per-query results"):
                df = read_csv_cached(str(per_query), stamp(per_query))
                wide(st.dataframe, df, hide_index=True)
                st.download_button("Download CSV", df.to_csv(index=False), "per_query.csv", "text/csv")
    if pngs:
        st.subheader("Charts")
        for tab, p in zip(st.tabs([CHART_NAMES.get(p.name, p.stem.replace("_", " ")) for p in pngs]), pngs):
            with tab:
                wide(st.image, chart_bytes_cached(str(p), stamp(p)),
                     caption=CHART_ALT.get(p.name, CHART_NAMES.get(p.name, p.stem)))
    elif summary is not None:
        st.caption("No charts yet: `python eval/run_benchmark.py --split test --plots`")


# ----------------------------------------------------------------- logs
def logs_page() -> None:
    """Render the Logs tab from runs.jsonl (config.log_path): every logged query, the thresholds the optimizer has
    learned, and the configuration. Unreadable lines are skipped and reported, never fatal."""
    df, skipped = runs_frame_cached(str(cfg.log_path), stamp(cfg.log_path))
    st.caption(f"`{Path(cfg.log_path).name}` in `{shown_dir(Path(cfg.log_path).parent)}`")
    if skipped:
        st.warning(f"{skipped} line(s) of the log could not be read (cut short or edited) and are skipped.")
    if "simulated" in df and df["simulated"].fillna(False).astype(bool).any():
        n_sim = int(df["simulated"].fillna(False).astype(bool).sum())
        html(banner("simulated", f"{n_sim} of {len(df)} logged runs are {SIMULATED_LABEL}",
                    body='See the "simulated" column.'))
    if df.empty:
        st.info("No logged queries yet: every query routed on the Live Router tab is logged here, with its path, "
                "models, confidence, cost, latency and whether it escalated.")
    else:
        k = st.columns(5)
        k[0].metric("Queries", len(df))
        k[1].metric("Avg cost", fmt_usd(float(pd.to_numeric(df["cost_usd"], errors="coerce").mean())))
        k[2].metric("Avg latency", fmt_ms(float(pd.to_numeric(df["latency_ms"], errors="coerce").mean())))
        k[3].metric("Escalation rate", f"{df['escalated'].astype(bool).mean():.0%}")
        k[4].metric("Sent to human review", int(df["needs_human_review"].astype(bool).sum())
                    if "needs_human_review" in df else 0)
        wide(st.dataframe, df.iloc[::-1], hide_index=True)
        st.download_button("Download the log (CSV)", df.to_csv(index=False), "runs.csv", "text/csv")
    st.subheader("Learned thresholds")
    hist_file = cfg.optimizer.history_file
    png = thresholds_png_cached(str(hist_file), stamp(hist_file))
    if png:
        wide(st.image, png, caption=CHART_ALT["thresholds.png"])
    else:
        st.caption("No optimizer updates yet: route labelled queries, or run `python scripts/optimize_thresholds.py`.")
    with st.expander("Configuration in force"):
        k = st.columns(3)
        for col, tier in zip(k, ("low", "medium", "high")):
            col.metric(f"Accept threshold · {tier} risk", f"{cfg.thresholds.accept[tier]:.2f}")
        if cfg.tuned and cfg.tuned.get("params"):
            st.caption(f"Thresholds and gates tuned on the dev split ({cfg.tuned.get('created')})")
        wide(st.dataframe, pd.DataFrame([{"role": sp.role, "provider": sp.provider, "model": sp.model,
                                           "input $/M": sp.input_usd_per_m, "output $/M": sp.output_usd_per_m}
                                          for sp in (cfg.small, cfg.medium, cfg.large, cfg.verifier, cfg.estimator)]),
             hide_index=True)


# ----------------------------------------------------------------- layout
header()
tab_live, tab_bench, tab_logs = st.tabs(["🚀 Live Router", "📊 Benchmark", "🧾 Logs"])
with tab_live:
    safely(live_router, "Live Router")
with tab_bench:
    safely(benchmark_page, "Benchmark")
with tab_logs:
    safely(logs_page, "Logs")
