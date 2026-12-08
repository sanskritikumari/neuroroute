"""app.py executed end to end against a recording streamlit stand-in (mock mode), plus ui/view.py helpers."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

from config import ROOT, load_config
from tests import st_stub as st
from ui.view import (ALL_EXAMPLES, EXAMPLES, Ledger, baseline_estimate, escalation_summary, confidence_html, graph_dot, node_cards,
                     signal_rows)

APP = str(ROOT / "app.py")


@pytest.fixture
def app(monkeypatch):
    st.reset()
    monkeypatch.setitem(sys.modules, "streamlit", st.module())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def run(clicks=()):
        st.CHOICES.update({"Mode": "mock"})
        st.CLICKS.clear()
        st.CLICKS.update(clicks)
        st.CALLS.clear()
        st.run_app(APP)
        return st.texts()
    return run


def example_key(label_start: str) -> str:
    return "ex_" + next(e["label"] for e in ALL_EXAMPLES if e["label"].startswith(label_start))


# ----------------------------------------------------------------- live demo
def test_first_load_shows_tabs_prompt_and_six_examples(app):
    out = app()
    assert "cheapest path that is still confident" in out                       # the one-sentence explanation
    assert next(a for n, a, _ in st.CALLS if n == "tabs") == ["🚀 Live Router", "📊 Benchmark", "🧾 Logs"]
    ex = [a for n, a, k in st.CALLS if n == "button" and str(a).startswith(("⚡", "📄", "🧮", "💊", "🪜", "💰"))]
    assert len(ex) == 6 and out.count('class="nr-excard ') == 6                  # six cards, each a button
    for e in EXAMPLES:
        state, words = e["tag"]
        assert f"nr-badge nr-st-{state}" in out and words in out                 # its path tag, in its state colour
    assert 'class="nr-meter"' not in out                                         # the landing stays clean
    assert "No cap" in out and "nr-route" in out                                 # the budget's live route label


def test_example_button_runs_and_shows_everything(app):
    out = app(clicks={example_key("🧾")})
    assert "19.93" in out and "nr-answer" in out                               # the answer card
    assert "nr-table" in out and "Running cost" in out                         # per-node cost / latency table
    dots = [a for n, a, _ in st.CALLS if n == "graphviz_chart"]
    assert dots and "vision" in dots[0] and "small_llm" in dots[0]            # the flow
    assert "nr-card" in out and "Tesseract OCR" in out                         # per-node cards with model
    assert "<svg" in out and "threshold" in out                                # gauge
    assert "No escalation needed" in out or "ESCALATED" in out                # one of the two banners
    assert "Saved" in out and "vs always-large" in out                         # the meter
    assert st.session_state["ledger"].n == 1


def test_escalation_banner_and_running_meter(app):
    app(clicks={example_key("🪜")})
    out = app(clicks={example_key("💊")})                                     # same session: meter accumulates
    # the drug dose is planned straight at the top tier: the high-risk state, with its shield icon and label
    assert 'nr-banner nr-st-high_risk' in out and "ESCALATED UP FRONT" in out and "HIGH RISK" in out
    assert st.session_state["ledger"].n == 2 and "2 queries" in out


def test_step_list_view(app):
    app(clicks={example_key("💊")})                     # planned straight at multi-model + verify: one step
    st.CHOICES["View"] = "Step list"
    out = app()
    assert "nr-flow" in out and "Step 1" in out and "multi-model" in out


# ----------------------------------------------------------------- other pages
def test_benchmark_tab_with_results(app):
    if not (ROOT / "results" / "summary.csv").exists():
        pytest.skip("no benchmark results in this checkout")
    out = app()
    assert any(n == "dataframe" for n, _, _ in st.CALLS) and "split" in out
    charts = [(a, k) for n, a, k in st.CALLS if n == "image"]
    assert charts and all(isinstance(a, bytes) and a[:8] == b"\x89PNG\r\n\x1a\n" for a, _ in charts)   # chart PNGs
    assert all(len(k.get("caption", "")) > 40 for _, k in charts)                             # each described


def test_logs_tab_shows_logged_runs(app):
    app(clicks={example_key("🪜")})
    out = app()
    assert "Learned thresholds" in out and any(n == "metric" and a == "Queries" for n, a, _ in st.CALLS)


# ----------------------------------------------------------------- view helpers
@pytest.fixture(scope="module")
def med():
    from components import build_components
    from pipeline import NeuroRoute

    from dataclasses import replace

    cfg = load_config("mock")
    cfg.escalation = replace(cfg.escalation, high_risk_direct=False)   # the two-step path: large, then multi-model
    return NeuroRoute(cfg, build_components(cfg, prefer_chroma=False)).run(
        "What is the maximum daily dose of Zorvatin for adults?", log=False).to_dict()


@pytest.fixture(scope="module")
def med_direct():
    from components import build_components
    from pipeline import NeuroRoute

    cfg = load_config("mock")                                          # default: planned straight at the top tier
    return NeuroRoute(cfg, build_components(cfg, prefer_chroma=False)).run(
        "What is the maximum daily dose of Zorvatin for adults?", log=False).to_dict()


def test_up_front_escalation_banner(med_direct):
    from ui.view import escalation_html

    s = escalation_summary(med_direct)
    assert s["up_front"] and s["count"] == 1 and s["path"].startswith("large model (skipped) → multi-model + verify")
    html = escalation_html(med_direct)
    assert "nr-st-high_risk" in html and "ESCALATED UP FRONT" in html and "<svg" in html
    dot = graph_dot(med_direct)
    assert "cluster_0" in dot and "cluster_1" not in dot


def test_graph_dot_is_valid_and_shows_escalation(med, tmp_path):
    import shutil
    import subprocess

    dot = graph_dot(med)
    assert "cluster_0" in dot and "cluster_1" in dot and "ESCALATE" in dot
    from ui.view import STATE_STYLE

    assert f'fillcolor="{STATE_STYLE["escalated"][0]}"' in dot and f'fillcolor="{STATE_STYLE["done"][0]}"' in dot
    assert "free" in dot                                         # the retrieval reused in step 2
    if shutil.which("dot"):
        r = subprocess.run(["dot", "-Tsvg"], input=dot, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_node_cards(med):
    cards = node_cards(med)
    assert [c["step"] for c in cards] == sorted(c["step"] for c in cards)
    ver = next(c for c in cards if c["component"] == "verifier")
    assert ver["model"] == "openai/gpt-oss-120b (SIMULATED)" and ver["output"].startswith("correct")
    assert all(c["cost"] == "—" for c in cards if c["status"] == "reused")


def test_escalation_summary(med):
    s = escalation_summary(med)
    assert s["count"] == 1 and s["path"] == "large model → multi-model + verify"
    assert s["reasons"][0].startswith("This is a high-risk medical question, so it always gets two models and a verifier")
    assert s["stop"].startswith("It stopped with")


def test_plain_reasons_read_like_sentences():
    from ui.view import plain_reason

    low = plain_reason({"trigger": "low_confidence", "from_tier": "small", "to_tier": "rag_medium", "confidence": 0.89,
                        "threshold": 0.9, "risk_tier": "low"})
    assert low == ("The small model answered with confidence 0.89, below the 0.90 needed for a low-risk answer, "
                   "so it moved up to retrieval + the medium model.")
    skip = plain_reason({"trigger": "low_confidence", "from_tier": "small", "to_tier": "large", "confidence": 0.5,
                         "threshold": 0.9, "risk_tier": "low", "skipped_tier": "rag_medium"})
    assert "did not fit the budget" in skip


def test_node_states_colour_the_graph_by_status(med):
    from ui.view import node_states

    st_ = node_states(med)
    assert {v for (i, _), v in st_.items() if i == 0} <= {"escalated", "pending", "error"}    # step 1 was escalated
    assert "done" in {v for (i, _), v in st_.items() if i == 1}                             # step 2 gave the answer


def test_live_run_tracks_pending_running_done_escalated():
    from components import build_components
    from pipeline import NeuroRoute
    from ui.view import LiveRun

    cfg = load_config("mock")
    seen, live = [], LiveRun(simulated=True)

    def listen(e):
        live.apply(e)
        seen.append(set(live.states.values()))

    NeuroRoute(cfg, build_components(cfg, prefer_chroma=False)).watch(listen).run(
        "What is the refund window for Helix Atlas Pro?", log=False)
    states = set().union(*seen)
    assert {"pending", "running", "done"} <= states and live.finished
    assert "cluster_0" in live.dot()
    if len(live.graphs) > 1:                                    # escalated: step 1's answer turns red
        assert live.states[(0, "answer")] == "escalated"


def test_review_banner_is_amber_with_its_reason(med_direct):
    from ui.view import review_html

    r = {**med_direct, "review": {"reason": "This is a high-stakes medical question. A person should check it."}}
    h = review_html(r)
    assert "nr-st-review" in h and "NEEDS HUMAN REVIEW" in h and "A person should check it." in h and "<svg" in h
    assert review_html({**med_direct, "review": None}) == ""


def test_gauge_and_signals(med):
    low = confidence_html(0.5, 0.7)
    assert "nr-conf-low" in low and "nr-st-escalated" in low and "below the 0.70 threshold" in low and "0.50" in low
    assert "width:50.0%" in low and "left:70.0%" in low                       # bar to the value, marker at threshold
    ok = confidence_html(0.9, 0.7)
    assert "nr-conf-ok" in ok and "nr-st-done" in ok and "meets the 0.70 threshold" in ok
    rows = signal_rows(med["confidence_detail"])
    assert rows[0]["key"] == "self_consistency" and any(r["used"] for r in rows)


def test_ledger_math():
    L = Ledger()
    L.add("a", {"total_cost_usd": 0.001, "total_latency_ms": 500, "final_tier": "small", "escalated": False},
          {"cost_usd": 0.004, "latency_ms": 2000, "source": "measured live"})
    L.add("b", {"total_cost_usd": 0.003, "total_latency_ms": 3000, "final_tier": "large", "escalated": True},
          {"cost_usd": 0.002, "latency_ms": 2000, "source": "estimate"})
    t = L.totals()
    assert t["saved_cost"] == pytest.approx(0.002) and t["saved_s"] == pytest.approx(0.5)
    assert t["saved_cost_pct"] == pytest.approx(100 / 3) and t["estimated"] == 1
    assert L.headline() == "Saved $0.0020 and 0.5 seconds vs always-large"
    L.add("c", {"total_cost_usd": 0.01, "total_latency_ms": 9000, "final_tier": "multi_verify", "escalated": True},
          {"cost_usd": 0.001, "latency_ms": 1000, "source": "estimate"})
    assert L.headline().startswith("Spent") and "slower" in L.headline()


def test_baseline_estimate_uses_large_prices():
    cfg = load_config("mock")
    b = baseline_estimate("What is the capital of Kenya?", cfg)
    assert b["cost_usd"] > 0 and b["source"] == "estimate"


def test_budget_cap_sliders_reach_the_pipeline(app):
    st.CHOICES.update({"Cap the budget": True, "Max cost per query ($)": 0.0001, "Max latency per query (s)": 0.5})
    out = app(clicks={example_key("💊")})
    assert "BUDGET LIMITED" in out and "nr-banner nr-st-notice" in out
    assert any(n == "select_slider" and a == "Max cost per query ($)" for n, a, _ in st.CALLS)



def test_live_router_tab_has_every_part(app):
    """The seven parts: examples, graph + status legend, gauge + signal bars, banners, node table, budget, meter."""
    out = app(clicks={example_key("📄")})
    calls = {(n, a) for n, a, _ in st.CALLS if isinstance(a, str)}
    assert sum(1 for n, a in calls if n == "button" and a.startswith(("⚡", "📄", "🧮", "💊", "🪜", "💰"))) == 6
    assert any(n == "graphviz_chart" for n, _, _ in st.CALLS) and "nr-legend" in out
    assert "threshold" in out and "nr-signals" in out                      # gauge + signal bars
    assert any(f"nr-banner nr-st-{s}" in out for s in ("escalated", "high_risk", "cheap"))   # escalation banner
    assert "nr-table" in out and "Running cost" in out                     # per-node model / latency / cost
    assert ("toggle", "Cap the budget") in calls and ("select_slider", "Max cost per query ($)") in calls
    assert "vs always-large" in out and ("Saved" in out or "Spent" in out)   # the running meter


def test_step_dots_draw_one_readable_chart_per_step(med):
    from ui.view import step_dots

    steps = step_dots(med)
    assert len(steps) == len(med["graphs"]) == 2
    first, up = steps[0]
    assert "cluster_0" in first and "cluster_1" not in first and up is not None and up["escalate"]
    last, none = steps[1]
    assert "cluster_1" in last and "from1" in last and "ans [" in last and none is None


def test_stop_below_threshold_is_never_called_not_needed(med_direct):
    from ui.view import escalation_html

    r = {**med_direct, "planned_jump": None, "met_threshold": False,
         "escalations": [{"escalate": False, "stop_reason": "top_tier"}]}
    h = escalation_html(r)
    assert "nr-st-notice" in h and "Not escalated" in h and "no higher tier" in h and "No escalation needed" not in h


# ----------------------------------------------------------------- the redesigned components
def test_meter_is_three_metric_cards_with_a_saved_accent(app):
    out = app(clicks={example_key("🪜")})
    meter = out[out.index('<div class="nr-meter">'):]
    assert meter.count('class="nr-metric') == 3
    for k in ("Cost", "Latency", "vs always-large"):
        assert k in meter
    led = st.session_state["ledger"].totals()
    assert ("nr-metric nr-st-saved" in meter) == (led["saved_cost"] >= 0)
    assert ("nr-metric nr-st-notice" in meter) == (led["saved_cost"] < 0)


def test_graph_arrows_anzac_escalations_dashed_prairie_and_node_figures(med):
    from ui import theme
    from ui.view import ESC_EDGE

    dot = graph_dot(med)
    assert f'edge [color="{theme.COLOR["accent"]}"' in dot
    if med.get("escalations") and any(d.get("escalate") for d in med["escalations"]):
        assert ESC_EDGE in dot and "style=dashed" in ESC_EDGE and theme.P["prairie_sand"] in ESC_EDGE
    assert 'class="nr-node nr-n-' in dot and "shape=box" in dot and "rounded" in dot
    t = next(t for t in med["trace"] if t["status"] == "ok")
    from ui.view import fmt_ms, fmt_usd
    assert fmt_ms(t["latency_ms"]) in dot and fmt_usd(t["cost_usd"]) in dot     # latency and cost on the node


def test_five_signal_bars_in_order_and_calculator_is_the_tool_signal():
    from ui.view import signal_bars, signals_html

    detail = {"signals": {"grounding": {"value": 1.0, "weight": 0.2, "available": True, "detail": "calculator matches (4)"},
                          "logprob": {"value": 0.9, "weight": 0.1, "available": True, "detail": "mean p"},
                          "verifier": {"value": None, "weight": 0.25, "available": False, "detail": ""},
                          "self_consistency": {"value": None, "weight": 0.3, "available": False, "detail": ""},
                          "cross_model": {"value": 1.0, "weight": 0.1, "available": True, "detail": ""}},
              "reason": "cheap signals are conclusive"}
    rows = signal_bars(detail)
    assert [r["key"] for r in rows[:5]] == ["logprob", "grounding", "tool", "verifier", "consistency"]
    assert rows[2]["used"] and rows[2]["value"] == 1.0 and not rows[1]["used"]
    assert rows[4]["detail"] == "cheap signals are conclusive" and rows[5]["rows"][0]["key"] == "cross_model"
    h = signals_html(detail)
    assert h.count('class="nr-sig') >= 5 and "Tool check" in h and "Also weighed" in h


def test_banners_are_one_sentence_with_the_reasoning_under_why(med_direct):
    from ui.view import escalation_html, review_html

    h = escalation_html(med_direct)
    body = h[h.index('nr-banner-body">') + 16:h.index("</div>", h.index('nr-banner-body">'))]
    assert body.count(". ") == 0 and body.endswith(".")                    # one sentence
    assert '<details class="nr-why">' in h
    rv = {"reason": "Long. Reasoning. A person should check this answer before it is used.", "confidence": 0.5,
          "threshold": 0.88, "risk_category": "medical"}
    r = review_html({**med_direct, "review": rv})
    assert "nr-st-review" in r and "NEEDS HUMAN REVIEW" in r and "<svg" in r
    assert "confidence (0.50) is below the 0.88 required" in r and "Long. Reasoning." in r


def test_node_table_groups_by_step_without_an_index_column(med):
    from ui.view import node_table_html

    t = node_table_html(med)
    assert "<th>Step</th>" not in t and 'class="nr-step-row"' in t and "Step 1" in t
    assert 'class="num"' in t and "Running cost" in t and 'class="total"' in t


# ----------------------------------------------------------------- landing view and the route preview
def test_cards_set_their_own_budget_and_run_immediately(app):
    out = app(clicks={example_key("💰")})                    # the budget-limited card: one click, cap on, runs
    assert st.session_state["cap_on"] and st.session_state["cap_usd"] == 0.0002
    assert "BUDGET LIMITED" in out and st.session_state["ledger"].n == 1
    app(clicks={example_key("⚡")})                           # any other card turns the cap back off
    assert not st.session_state["cap_on"] and st.session_state["ledger"].n == 2


def test_example_tags_match_what_each_card_does(monkeypatch):
    from config import ROOT

    # the shipped config (tuned thresholds and logged tier costs), as the app runs it, not the tests' defaults
    monkeypatch.setenv("TUNED_FILE", str(ROOT / "data" / "tuned.json"))
    monkeypatch.setenv("TIER_COSTS_FILE", str(ROOT / "data" / "tier_costs.json"))
    from components import build_components
    from config import load_config
    from pipeline import NeuroRoute

    cfg = load_config("mock")
    nr = NeuroRoute(cfg, build_components(cfg))
    got = {}
    for ex in EXAMPLES:
        r = nr.run(ex["query"], log=False, use_semantic_cache=False, **ex.get("caps", {})).to_dict()
        got[ex["label"]] = r
    assert not got["⚡ Easy fact"]["escalated"] and got["⚡ Easy fact"]["final_tier"] == "small"
    assert "rag" in got["📄 Company docs"]["steps"][0]["signature"] and not got["📄 Company docs"]["escalated"]
    assert "calculator" in got["🧮 Math"]["steps"][0]["signature"]
    assert got["💊 Risky medical"]["final_tier"] == "multi_verify" and got["💊 Risky medical"]["risk_tier"] == "high"
    assert got["🪜 Forced escalation"]["escalated"]
    assert got["💰 Budget-limited"]["status"] == "budget_limited"


def test_route_preview_shows_how_a_cap_changes_the_route():
    from components import build_components
    from config import load_config
    from pipeline import NeuroRoute
    from ui.view import route_preview_html

    cfg = load_config("mock")
    nr = NeuroRoute(cfg, build_components(cfg))
    q = "What is the maximum daily dose of Zorvatin for adults?"
    free = nr.preview(q)
    assert free["start_tier"] == "multi_verify" and free["jump"] and free["signature"]
    capped = nr.preview(q, max_cost_usd=0.0005)
    assert capped["start_tier"] not in (None, "multi_verify") and capped["first_usd"] <= 0.0005
    h = route_preview_html(free, capped, "$0.0005")
    assert "No cap" in h and "starts at" in h and "instead of multi-model + verify" in h
    none = nr.preview(q, max_cost_usd=0.000001)
    assert none["start_tier"] is None and "nothing fits" in route_preview_html(free, none, "$0.000001")
    same = nr.preview("What is the capital of Canada?", max_cost_usd=0.025)
    assert "fits" in route_preview_html(nr.preview("What is the capital of Canada?"), same)
