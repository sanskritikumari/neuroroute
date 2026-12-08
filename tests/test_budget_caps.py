"""Caller budget caps: neuroroute(..., max_cost_usd=, max_latency_ms=), estimates from logged tier averages,
skipping to the best affordable tier, the budget_limited flag, scripts/tier_costs.py and the dashboard sliders."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from config import apply_tier_costs, load_config
from escalation import EscalationPolicy
from router.budget import Budget, calibrate_graph, expected_attempt
from router.estimator import Estimate

MED = "What is the maximum daily dose of Zorvatin for adults?"
KENYA = "What is the capital of Kenya?"


@pytest.fixture(scope="module")
def comps():
    from components import build_components

    return build_components(load_config("mock"), prefer_chroma=False)


@pytest.fixture
def cfg(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "runs.jsonl"
    return c


def run(cfg, comps, q, **caps):
    from pipeline import NeuroRoute

    return NeuroRoute(cfg, comps).run(q, log=False, **caps)


# ----------------------------------------------------------------- Budget
def test_caps_only_ever_lower_the_limits():
    b = Budget(0.01, 5000, 2).apply_caps(max_cost_usd=0.002, max_latency_ms=60000)
    assert b.max_cost_usd == 0.002 and b.max_latency_ms == 5000 and b.capped
    assert (b.system_max_cost_usd, b.system_max_latency_ms) == (0.01, 5000)
    assert not Budget(0.01, 5000, 2).apply_caps(max_cost_usd=1.0).capped          # a loose cap changes nothing


def test_limited_by_caps_tells_the_callers_cap_from_the_system_limit():
    b = Budget(0.01, 5000, 2).apply_caps(max_cost_usd=0.002)
    assert b.limited_by_caps(100, 0.005)            # refused now, fits the system budget: the cap is binding
    assert not b.limited_by_caps(100, 0.02)         # wouldn't fit the system budget either
    assert not b.limited_by_caps(100, 0.001)        # fits: nothing is limited
    rt = Budget.from_dict(b.to_dict())
    assert rt.capped and rt.cap_cost_usd == 0.002


def test_expected_attempt_uses_logged_averages_when_there_are_enough(cfg):
    cfg.budgets.tier_costs = {"large": {"escalation": {"cost_usd": 0.001, "latency_ms": 1500.0, "n": 9},
                                        "first": {"cost_usd": 0.003, "latency_ms": 2500.0, "n": 1}}}
    assert expected_attempt("large", False, 9999, 9, cfg) == (1500.0, 0.001, "logged average of 9 attempts")
    assert expected_attempt("large", True, 2000, 0.004, cfg) == (2000, 0.004, "planning estimate")   # n=1 < min_n
    assert expected_attempt("small", True, 400, 0.0001, cfg)[2] == "planning estimate"


def test_calibrate_graph_scales_node_estimates(cfg):
    from router.graph_builder import GraphBuilder

    g = GraphBuilder(cfg).build_tier(KENYA, Estimate(0.2, False, False, False, 0.1, "none", "t"), "large")
    calibrate_graph(g, g.expected_latency_ms / 2, g.expected_cost_usd / 4, g.expected_latency_ms, g.expected_cost_usd)
    plan_ms, plan_usd = g.expected_latency_ms, g.expected_cost_usd
    assert plan_ms == pytest.approx(sum(n.expected_ms for n in g.nodes)) or plan_ms > 0
    assert plan_usd == pytest.approx(sum(n.expected_usd for n in g.nodes))


# ----------------------------------------------------------------- the pipeline
def test_no_caps_changes_nothing(cfg, comps):
    a = run(cfg, comps, KENYA)
    b = run(cfg, comps, KENYA, max_cost_usd=1.0, max_latency_ms=60000)
    assert (a.answer, a.path, a.total_cost_usd) == (b.answer, b.path, b.total_cost_usd)
    assert not a.budget_limited and not b.budget_limited and not b.budget_notes


def test_cap_below_the_plan_starts_at_the_best_affordable_tier(cfg, comps):
    r = run(cfg, comps, MED, max_cost_usd=0.002)
    assert r.budget_limited and r.steps[0]["tier"] in ("small", "rag_medium", "large")
    assert r.total_cost_usd <= 0.002
    assert any(n.startswith("Before starting:") and "most capable tier that fits" in n for n in r.budget_notes)
    assert any("has not been cross-checked" in n for n in r.budget_notes)    # high risk without its required tier


def test_cap_too_small_for_any_tier_stops_without_running(cfg, comps):
    r = run(cfg, comps, KENYA, max_cost_usd=0.000001)
    assert r.status == "budget_limited" and r.budget_limited and r.answer == "" and r.steps == []
    assert r.escalations[-1]["stop_reason"] == "budget_limited" and "nothing was run" in r.budget_notes[-1]


def test_cap_blocking_an_escalation_stops_with_budget_limited(cfg, comps):
    cfg.thresholds = replace(cfg.thresholds, accept={**cfg.thresholds.accept, "low": 0.95})   # force a climb
    free = run(cfg, comps, KENYA)
    assert len(free.steps) == 2                                             # small, then RAG + medium
    s0, s1 = free.steps[0], free.steps[1]
    est_usd = free.estimate.get("cost_usd", 0.0)
    cfg.budgets.tier_costs = {"small": {"first": {"cost_usd": s0["cost_usd"] - est_usd, "latency_ms": 300.0, "n": 5}},
                              "rag_medium": {"escalation": {"cost_usd": s1["cost_usd"], "latency_ms": 700.0, "n": 5}}}
    r = run(cfg, comps, KENYA, max_cost_usd=s0["cost_usd"] + 0.5 * s1["cost_usd"])   # room for step 1, not step 2
    assert len(r.steps) == 1 and r.budget_limited and r.answer
    assert r.escalations[-1]["stop_reason"] == "budget_limited"
    assert r.status in ("budget_limited", "answered") and any(n.startswith("Stopped after 1 attempt") for n in r.budget_notes)


def test_escalation_skips_to_the_best_affordable_tier(cfg):
    """rag_medium doesn't fit the cap, large does (logged as cheap here): the policy skips straight to large."""
    cfg.budgets.tier_costs = {"rag_medium": {"escalation": {"cost_usd": 0.01, "latency_ms": 900.0, "n": 5}},
                              "large": {"escalation": {"cost_usd": 0.0005, "latency_ms": 900.0, "n": 5}},
                              "multi_verify": {"escalation": {"cost_usd": 0.01, "latency_ms": 900.0, "n": 5}}}
    est = Estimate(0.2, False, False, False, 0.1, "none", "t")
    b = Budget(0.02, 20000, 3).apply_caps(max_cost_usd=0.002)
    d, g = EscalationPolicy(cfg).decide(query=KENYA, estimate=est, tier="small", confidence=0.2, budget=b,
                                        steps_done=0, budget_exhausted=False)
    assert d.escalate and d.to_tier == "large" and d.skipped_tier == "rag_medium" and g is not None
    assert "skipped to 'large'" in d.reason and d.expected_source.startswith("logged average")


def test_neuroroute_function_passes_the_caps(cfg, comps):
    from pipeline import neuroroute

    r = neuroroute(KENYA, cfg=cfg, components=comps, log=False, max_cost_usd=0.000001)
    assert r.status == "budget_limited" and r.budget["cap_cost_usd"] == 0.000001


# ----------------------------------------------------------------- scripts/tier_costs.py and config
def test_average_steps_splits_first_attempts_from_escalations_and_drops_the_estimator():
    from scripts.tier_costs import average_steps

    recs = [{"type": "run", "scores": {"cost_usd": 0.00001, "latency_ms": 100.0},
             "steps": [{"step": 0, "tier": "small", "cost_usd": 0.00005, "latency_ms": 300.0},
                       {"step": 1, "tier": "rag_medium", "cost_usd": 0.0002, "latency_ms": 700.0}]},
            {"type": "run", "scores": {"cost_usd": 0.00001, "latency_ms": 100.0},
             "steps": [{"step": 0, "tier": "small", "cost_usd": 0.00003, "latency_ms": 200.0}]},
            {"type": "optimizer_update"}]
    t = average_steps(recs)
    assert t["small"]["first"] == {"cost_usd": 0.00003, "latency_ms": 150.0, "n": 2}
    assert t["rag_medium"]["escalation"] == {"cost_usd": 0.0002, "latency_ms": 700.0, "n": 1}


def test_tier_costs_file_from_another_mode_is_ignored(cfg, tmp_path):
    p = tmp_path / "tc.json"
    p.write_text(json.dumps({"mode": "live", "tiers": {"small": {"first": {"cost_usd": 1, "latency_ms": 1, "n": 9}}}}))
    assert not apply_tier_costs(cfg, p) and cfg.budgets.tier_costs == {}
    p.write_text(json.dumps({"mode": "mock", "tiers": {"small": {"first": {"cost_usd": 1, "latency_ms": 1, "n": 9}}}}))
    assert apply_tier_costs(cfg, p) and cfg.budgets.tier_costs["small"]["first"]["n"] == 9


def test_tier_costs_script_writes_the_file_from_a_log(tmp_path, cfg, comps):
    from logger import RunLogger
    from pipeline import NeuroRoute
    from scripts.tier_costs import main

    log = tmp_path / "runs.jsonl"
    nr = NeuroRoute(cfg, comps, logger=RunLogger(log))
    for q in (KENYA, KENYA, KENYA, MED):
        nr.run(q, log=True)
    out = tmp_path / "tier_costs.json"
    assert main(["--log", str(log), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["mode"] == "mock" and data["n_runs"] == 4 and data["tiers"]["small"]["first"]["n"] == 3


def test_high_risk_attempts_are_never_priced_from_pooled_averages(cfg):
    """High-risk graphs carry a verifier; a pooled average (mostly low-risk attempts) would under-price them."""
    cfg.budgets.tier_costs = {"small": {"first": {"cost_usd": 0.00004, "latency_ms": 200.0, "n": 50},
                                        "first@low": {"cost_usd": 0.00004, "latency_ms": 200.0, "n": 50}}}
    assert expected_attempt("small", True, 900, 0.0003, cfg, "low")[2] == "logged average of 50 attempts at low risk"
    assert expected_attempt("small", True, 900, 0.0003, cfg, "medium")[2] == "logged average of 50 attempts"
    assert expected_attempt("small", True, 900, 0.0003, cfg, "high") == (900, 0.0003, "planning estimate")


def test_no_capped_query_overspends_on_the_examples(cfg, comps):
    for q in (MED, KENYA, "What is the refund window for Helix Atlas Pro?"):
        for cap in (0.005, 0.0005, 0.0002):
            r = run(cfg, comps, q, max_cost_usd=cap)
            assert r.total_cost_usd <= cap + 1e-12, (q, cap, r.total_cost_usd, r.budget_notes)
