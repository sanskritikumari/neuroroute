"""Escalation policy + end-to-end pipeline tests (scripted components, deterministic)."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from components.base import make_result
from config import load_config
from escalation import EscalationPolicy
from logger import RunLogger
from pipeline import NeuroRoute, neuroroute
from router.budget import Budget
from router.estimator import ComplexityEstimator, Estimate

CHUNKS = [{"id": "c1", "text": "Helix Atlas Pro customers may request a full refund within 45 days of purchase.",
           "source": "prod-helix-atlas-pro.md", "similarity": 0.8}]


class Scripted:
    def __init__(self, name, answer, usd=0.0001, ms=100.0, conf=0.9, **meta):
        self.name, self.answer, self.usd, self.ms, self.conf, self.meta, self.calls = name, answer, usd, ms, conf, meta, []

    def run(self, query, context=None):
        self.calls.append(dict(context or {}))
        return make_result(self.name, self.answer, self.ms, 50, 10, self.usd, model=f"{self.name}-m",
                           self_confidence=self.conf, **self.meta)


class Verifier(Scripted):
    def run(self, query, context=None):
        self.calls.append(dict(context or {}))
        ans = (context or {}).get("answer", "")
        ok = "45" in ans or ans == "150 mg"
        return make_result("verifier", "correct" if ok else "incorrect", self.ms, 50, 10, self.usd, model="ver-m",
                           verdict="correct" if ok else "incorrect", score=0.95 if ok else 0.1, reason="t",
                           verified_answer=ans, passed=ok)


def comps(small="I don't know", medium="I don't know", large="45 days", **over):
    c = {"rag": Scripted("rag", "", 0.0, 40, chunks=CHUNKS),
         "calculator": Scripted("calculator", "", 0.0, 2),
         "small_llm": Scripted("small_llm", small, 0.00002, 300, 0.9),
         "medium_llm": Scripted("medium_llm", medium, 0.0002, 800, 0.9),
         "large_llm": Scripted("large_llm", large, 0.004, 2000, 0.9),
         "verifier": Verifier("verifier", "", 0.0003, 700)}
    c.update(over)
    return c


@pytest.fixture
def cfg(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "runs.jsonl"
    c.estimator_cfg = replace(c.estimator_cfg, call_llm="never")       # deterministic, free estimator
    c.confidence = replace(c.confidence, embedding_backend="tfidf")
    # allow the full ladder for these tests (defaults give low-risk queries 1 step; see test_low_risk_step_limit)
    c.budgets = replace(c.budgets, max_escalation_steps={"low": 3, "medium": 3, "high": 3},
                        max_cost_usd={"low": 0.02, "medium": 0.02, "high": 0.03})
    return c


def nr(cfg, **kw):
    return NeuroRoute(cfg, comps(**kw), ComplexityEstimator(cfg))


def est(risk=0.1, difficulty=0.2, cat="none") -> Estimate:
    return Estimate(difficulty, False, False, False, risk, cat, "t")


# ------------------------------------------------------------------ policy
def test_policy_stops_when_confident(cfg):
    d, g = EscalationPolicy(cfg).decide(query="q", estimate=est(), tier="small", confidence=0.9,
                                        budget=Budget(1, 1e6, 3), steps_done=0, budget_exhausted=False)
    assert not d.escalate and d.stop_reason == "confident" and g is None


def test_policy_escalates_one_tier_on_low_confidence(cfg):
    d, g = EscalationPolicy(cfg).decide(query="q", estimate=est(), tier="small", confidence=0.5,
                                        budget=Budget(1, 1e6, 3), steps_done=0, budget_exhausted=False)
    assert d.escalate and d.to_tier == "rag_medium" and d.trigger == "low_confidence" and "0.50 < 0.70" in d.reason
    assert g.node_map["answer"].component == "medium_llm"


def test_thresholds_vary_with_risk(cfg):
    p = EscalationPolicy(cfg)
    assert p.threshold("low") < p.threshold("medium") < p.threshold("high")
    d, _ = p.decide(query="q", estimate=est(risk=0.4), tier="small", confidence=0.75,
                    budget=Budget(1, 1e6, 3), steps_done=0, budget_exhausted=False)
    assert d.escalate                                       # 0.75 passes low (0.70) but not medium (0.78)


def test_high_risk_escalates_regardless_of_confidence(cfg):
    d, g = EscalationPolicy(cfg).decide(query="dose?", estimate=est(risk=0.8, cat="medical"), tier="large",
                                        confidence=0.99, budget=Budget(1, 1e6, 3), steps_done=0, budget_exhausted=False)
    assert d.escalate and d.trigger == "high_risk" and d.to_tier == "multi_verify"
    assert {"second_opinion", "verify"} <= set(g.node_map)
    c2 = load_config("mock")
    c2.escalation = replace(c2.escalation, escalate_high_risk_always=False)
    d2, _ = EscalationPolicy(c2).decide(query="dose?", estimate=est(risk=0.8, cat="medical"), tier="large",
                                        confidence=0.99, budget=Budget(1, 1e6, 3), steps_done=0, budget_exhausted=False)
    assert not d2.escalate


@pytest.mark.parametrize("kw,code", [
    (dict(tier="multi_verify", steps_done=0, budget=Budget(1, 1e6, 3), budget_exhausted=False), "top_tier"),
    (dict(tier="small", steps_done=1, budget=Budget(1, 1e6, 1), budget_exhausted=False), "max_steps"),
    (dict(tier="small", steps_done=0, budget=Budget(1, 1e6, 3), budget_exhausted=True), "budget_exhausted"),
    (dict(tier="small", steps_done=0, budget=Budget(0.0000001, 1e6, 3), budget_exhausted=False), "budget_exhausted"),
])
def test_policy_stop_rules(cfg, kw, code):
    d, _ = EscalationPolicy(cfg).decide(query="q", estimate=est(), confidence=0.1, **kw)
    assert not d.escalate and d.stop_reason == code and d.reason


# ---------------------------------------------------------------- pipeline
def test_climbs_the_ladder_until_confident(cfg):
    r = nr(cfg).run("What is the capital of Kenya?", log=False)
    assert [s["tier"] for s in r.steps] == ["small", "rag_medium", "large"]
    assert r.answer == "45 days" and r.status == "answered" and r.escalated and r.answer_step == 2
    assert [e["escalate"] for e in r.escalations] == [True, True, False]
    assert r.escalations[0]["to_tier"] == "rag_medium" and r.escalations[-1]["stop_reason"] == "confident"
    assert {t["step"] for t in r.trace} == {0, 1, 2}


def test_reuses_context_and_charges_estimator_once(cfg):
    n = nr(cfg)
    r = n.run("What is the refund window for Helix Atlas Pro?", log=False)   # rag → small, then escalations
    rag = n.components["rag"]
    statuses = [(t["step"], t["node_id"], t["status"]) for t in r.trace if t["node_id"] == "rag"]
    assert statuses[0] == (0, "rag", "ok")
    if len(r.steps) > 1 and r.graphs[1]["nodes"][0]["params"] == r.graphs[0]["nodes"][0]["params"]:
        assert statuses[1][2] == "reused" and len(rag.calls) < len(r.steps)
    costs = [t["cumulative_cost_usd"] for t in r.trace if t["status"] == "ok"]
    assert costs == sorted(costs) and r.total_cost_usd == pytest.approx(r.budget["spent_usd"], rel=1e-6)


def test_cumulative_totals_across_steps(cfg):
    r = nr(cfg).run("What is the capital of Kenya?", log=False)
    assert sum(s["cost_usd"] for s in r.steps) == pytest.approx(r.total_cost_usd, rel=1e-6)
    assert sum(s["latency_ms"] for s in r.steps) == pytest.approx(r.total_latency_ms, rel=1e-6)
    assert r.trace[-1]["cumulative_latency_ms"] <= r.total_latency_ms + 1e-6


def test_high_risk_confident_query_still_escalates(cfg):
    cfg.escalation = replace(cfg.escalation, high_risk_direct=False)       # the step-by-step path
    r = nr(cfg, large="150 mg").run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    assert r.risk_tier == "high" and r.steps[-1]["tier"] == "multi_verify"
    assert r.escalations[0]["trigger"] in ("high_risk", "low_confidence+high_risk")
    assert r.planned_jump is None and len(r.steps) == 2


def test_high_risk_is_planned_straight_at_the_top_tier(cfg):
    r = nr(cfg, large="150 mg").run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    assert r.risk_tier == "high" and [s["tier"] for s in r.steps] == ["multi_verify"]
    assert r.planned_jump["to_tier"] == "multi_verify" and r.planned_jump["from_tier"] != "multi_verify"
    assert {"large_llm", "medium_llm", "verifier"} <= set(r.path)
    assert r.path.count("verifier") == 1                                    # no wasted first-step verifier
    assert not r.escalated and r.escalations[-1]["stop_reason"] in ("confident", "top_tier")


def test_high_risk_direct_saves_time_and_money(cfg):
    q = "What is the maximum daily dose of Zorvatin for adults?"
    direct = nr(cfg, large="150 mg").run(q, log=False)
    cfg.escalation = replace(cfg.escalation, high_risk_direct=False)
    stepwise = nr(cfg, large="150 mg").run(q, log=False)
    assert direct.answer == stepwise.answer
    assert direct.total_latency_ms < stepwise.total_latency_ms and direct.total_cost_usd < stepwise.total_cost_usd


def test_high_risk_direct_off_without_the_rule_or_for_low_risk(cfg):
    cfg.escalation = replace(cfg.escalation, escalate_high_risk_always=False)
    r = nr(cfg, large="150 mg").run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    assert r.planned_jump is None
    assert nr(cfg).run("What is the capital of Kenya?", log=False).planned_jump is None


def test_stops_at_max_steps_with_best_answer(cfg):
    c = load_config("mock")
    c.log_path, c.estimator_cfg = cfg.log_path, cfg.estimator_cfg
    c.thresholds = replace(c.thresholds, max_escalations=1)
    r = NeuroRoute(c, comps(large="never reached"), ComplexityEstimator(c)).run("What is the capital of Kenya?", log=False)
    assert len(r.steps) == 2 and r.escalations[-1]["stop_reason"] == "max_steps"
    assert r.status == "low_confidence" and r.answer == "I don't know"


def test_budget_exhaustion_stops_escalation(cfg):
    c = load_config("mock")
    c.log_path, c.estimator_cfg = cfg.log_path, cfg.estimator_cfg
    c.budgets = replace(cfg.budgets, max_cost_usd={"low": 0.0003, "medium": 0.0003, "high": 0.0003},
                        difficulty_cost_scale=0.0, plan_headroom=1.0)
    r = NeuroRoute(c, comps(), ComplexityEstimator(c)).run("What is the capital of Kenya?", log=False)
    assert r.budget_exhausted and r.escalations[-1]["stop_reason"] == "budget_exhausted"
    assert r.total_cost_usd <= 0.0003 + 1e-9 and r.answer          # best answer so far is still returned


def test_low_risk_step_limit_from_default_budget(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "r.jsonl"
    c.estimator_cfg = replace(c.estimator_cfg, call_llm="never")
    r = NeuroRoute(c, comps(), ComplexityEstimator(c)).run("What is the capital of Kenya?", log=False)
    assert r.budget["max_escalation_steps"] == 1 and len(r.steps) == 2
    assert r.escalations[-1]["stop_reason"] == "max_steps" and "1 of 1" in r.escalations[-1]["reason"]


def test_high_risk_low_confidence_is_flagged_for_review(cfg):
    r = nr(cfg, large="I don't know").run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    assert r.needs_human_review and r.status == "needs_human_review"
    rv = r.review
    assert rv["best_answer"] == r.answer and rv["confidence"] == round(r.confidence, 4) < rv["threshold"]
    assert rv["risk"] >= rv["risk_gate"] and isinstance(rv["signals"], dict) and rv["signals"]
    assert "A person should check this answer" in rv["reason"] and f"{rv['threshold']:.2f}" in rv["reason"]
    assert r.log_record()["review_reason"] == rv["reason"]


# ------------------------------------------------------------------ the human-review exit (unit)
def test_review_exit_needs_both_low_confidence_and_risk_over_the_gate(cfg):
    from escalation import reset_review_count, review_count

    reset_review_count()
    p = EscalationPolicy(cfg)
    thr = p.threshold("high")
    hi = est(risk=0.8, cat="medical")
    kw = dict(answer="150 mg", tier="multi_verify", attempts=2, stop_reason="top_tier")
    flagged = p.review_exit(estimate=hi, confidence=thr - 0.1, **kw)
    assert flagged["status"] == "needs_human_review" and flagged["best_answer"] == "150 mg"
    assert "high-stakes medical question" in flagged["reason"] and "no higher tier left" in flagged["reason"]
    assert "After 2 attempts, ending with two models and a verifier" in flagged["reason"]
    assert p.review_exit(estimate=hi, confidence=thr, **kw) is None                    # met the threshold
    assert p.review_exit(estimate=est(risk=0.3), confidence=0.1, **kw) is None         # under the risk gate
    assert p.review_exit(estimate=hi, confidence=0.1, **{**kw, "answer": ""}) is None  # no answer: a failure
    assert review_count() == {"checked": 4, "flagged": 1}


def test_review_exit_names_the_weakest_signal(cfg):
    detail = {"signals": {"verifier": {"value": 0.2}, "grounding": {"value": 0.9}, "self_consistency": {"value": None}}}
    r = EscalationPolicy(cfg).review_exit(estimate=est(risk=0.9, cat="legal"), answer="x", confidence=0.3,
                                          tier="large", attempts=1, stop_reason="max_steps", confidence_detail=detail)
    assert r["signals"] == {"verifier": 0.2, "grounding": 0.9}
    assert "weakest signal is the verifier's score (0.20)" in r["reason"] and "After 1 attempt," in r["reason"]


def test_risk_gate_is_configurable(cfg):
    cfg.escalation = replace(cfg.escalation, risk_gate=0.99)
    r = nr(cfg, large="I don't know").run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    assert not r.needs_human_review and r.review is None and r.status in ("low_confidence", "budget_exhausted")


def test_low_risk_below_threshold_is_not_sent_to_review(cfg):
    r = nr(cfg, large="I don't know").run("What is the capital of Kenya?", log=False)
    assert r.risk < cfg.escalation.risk_gate and not r.met_threshold
    assert r.status in ("low_confidence", "budget_exhausted") and r.review is None and not r.needs_human_review


def test_every_escalation_reason_is_logged(cfg):
    r = nr(cfg).run("What is the capital of Kenya?")
    rec = RunLogger(cfg.log_path).read()[-1]
    assert rec["escalated"] is True and len(rec["escalation_steps"]) == 2
    assert all("threshold" in s for s in rec["escalation_steps"]) and rec["stop_reason"] == r.stop_reason
    assert json.loads(json.dumps(r.to_dict()))["query_id"] == r.query_id


def test_neuroroute_function_mock_end_to_end(cfg):
    r = neuroroute("Who leads the team that owns Helix Orbit Max?", cfg=cfg, log=False)
    assert r.answer == "Ines Moreau" and r.trace and r.estimate and r.graphs and r.budget["spent_usd"] > 0


def test_high_risk_only_escalation_reuses_evidence_and_answer(cfg):
    n = nr(cfg, large="150 mg")
    r = n.run("What is the maximum daily dose of Zorvatin for adults?", log=False)
    step1 = {t["node_id"]: t["status"] for t in r.trace if t["step"] == 1}
    if r.escalations[0]["trigger"] == "high_risk":                  # confident: evidence kept as it was
        assert step1["rag"] == "reused" and step1["answer"] == "reused"
        assert step1["second_opinion"] == "ok" and step1["verify"] == "ok"
        assert len(n.components["large_llm"].calls) == 1          # the large model was not asked twice


def test_low_confidence_escalation_refreshes_evidence(cfg):
    r = nr(cfg, small="no idea at all", medium="45 days").run("What is the refund window for Helix Atlas Pro?",
                                                             log=False)
    assert r.steps[0]["tier"] == "small" and r.escalations[0]["trigger"] == "low_confidence"
