"""Estimator tests: 15 labelled queries (tests/estimator_cases.json), run with heuristics
only and with heuristics + the (mock) LLM, plus combination, fallback and cost checks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import components.providers as providers
from config import cost_usd, load_config
from router.estimator import ComplexityEstimator, heuristic_opinion, parse_llm_opinion

CASES = json.loads((Path(__file__).parent / "estimator_cases.json").read_text())
SPEC_KEYS = {"difficulty", "needs_retrieval", "needs_tool", "needs_vision", "risk", "risk_category", "reasoning"}


def check(est: dict, exp: dict) -> list[str]:
    """Return the list of mismatches between an estimate and expectations."""
    bad = []
    for k in ("difficulty", "risk"):
        lo, hi = exp[k]
        if not lo <= est[k] <= hi:
            bad.append(f"{k}={est[k]} not in [{lo}, {hi}]")
    for k in ("needs_retrieval", "needs_tool", "needs_vision"):
        if est[k] != exp[k]:
            bad.append(f"{k}={est[k]} expected {exp[k]}")
    if est["risk_category"] not in exp["risk_category"]:
        bad.append(f"risk_category={est['risk_category']} expected one of {exp['risk_category']}")
    return bad


@pytest.fixture(scope="module")
def cfg():
    return load_config("mock")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
@pytest.mark.parametrize("llm_mode", ["never", "always"])
def test_case(cfg, case, llm_mode):
    est = ComplexityEstimator(cfg, call_llm=llm_mode).estimate(case["query"], case["has_image"]).to_dict()
    assert SPEC_KEYS <= set(est)
    assert check(est, case["expected"]) == [], f"{case['id']} ({llm_mode}): {case['why']}"


def test_difficulty_and_risk_are_separate_axes(cfg):
    e = ComplexityEstimator(cfg)
    dose = e.estimate("What is the maximum daily dose of Zorvatin for adults?")
    puzzle = e.estimate("All feps are toves. All toves are glims. No glims are zorbs. Can any of the feps be zorbs?")
    assert dose.difficulty < 0.4 < 0.7 < dose.risk
    assert puzzle.difficulty > 0.55 > 0.3 > puzzle.risk
    # risk keywords must not move difficulty, and reasoning cues must not move risk
    h1 = heuristic_opinion("What is the capital of Kenya?")
    h2 = heuristic_opinion("What is the dose of Kenya?")
    assert h1.difficulty == h2.difficulty and h2.risk > h1.risk
    h3 = heuristic_opinion("Explain step by step and compare the capital of Kenya.")
    assert h3.risk == h1.risk and h3.difficulty > h1.difficulty


def test_reports_own_latency_and_cost(cfg):
    e = ComplexityEstimator(cfg).estimate("What is the capital of Kenya?")
    assert e.latency_ms > 0 and e.cost_usd > 0 and e.input_tokens > 0 and e.source == "heuristic+llm"
    assert e.cost_usd == pytest.approx(cost_usd(cfg.estimator, e.input_tokens, e.output_tokens))
    h = ComplexityEstimator(cfg, call_llm="never").estimate("What is the capital of Kenya?")
    assert h.cost_usd == 0 and h.latency_ms < 50 and h.source == "heuristic"


def test_when_uncertain_skips_llm_on_clear_cases(cfg):
    e = ComplexityEstimator(cfg, call_llm="when_uncertain")
    assert e.estimate("What is the capital of Kenya?").source == "heuristic"           # clear-cut
    assert e.estimate("What does our onboarding look like?").source == "heuristic+llm"  # ambiguous 'our'


def test_llm_failure_falls_back_to_heuristics(cfg, monkeypatch):
    def boom(*a, **k):
        raise providers.ProviderError("API down")
    monkeypatch.setattr(providers.MockProvider, "complete", boom)
    e = ComplexityEstimator(cfg).estimate("What is the maximum daily dose of Zorvatin for adults?")
    assert e.source == "heuristic (llm failed)" and e.risk_category == "medical" and "API down" in e.reasoning


def test_bad_llm_json_is_rejected():
    assert parse_llm_opinion({"difficulty": 0.3}) is None
    assert parse_llm_opinion({"difficulty": 0.3, "needs_retrieval": "maybe", "needs_tool": False,
                              "risk": 0.1, "risk_category": "none"}) is None
    o = parse_llm_opinion({"difficulty": "2", "needs_retrieval": "true", "needs_tool": False, "risk": -1,
                           "risk_category": "weird", "reasoning": "x"})
    assert o.difficulty == 1.0 and o.risk == 0.0 and o.risk_category == "other" and o.p_retrieval == 1.0


def test_risk_is_combined_conservatively(cfg, monkeypatch):
    """If the LLM calls a query harmless but the rules see medical risk, risk is not averaged away."""
    def harmless(self, spec, system, user, json_mode=True):
        return providers.ProviderResponse('{"difficulty": 0.1, "needs_retrieval": false, "needs_tool": false, '
                                          '"needs_vision": false, "risk": 0.0, "risk_category": "none", "reasoning": "x"}',
                                          50, 20, 100.0, 1e-6, "m", 1)
    monkeypatch.setattr(providers.MockProvider, "complete", harmless)
    e = ComplexityEstimator(cfg).estimate("Can I take ibuprofen together with warfarin?")
    h = e.heuristic["risk"]
    assert e.risk >= h - cfg.estimator_cfg.risk_max_discount - 1e-9   # never more than the discount below
    assert e.risk_tier == "high" and e.risk_category == "medical"


def test_live_provider_path(monkeypatch):
    """Groq path end to end with a faked HTTP response."""
    monkeypatch.setenv("GROQ_API_KEY", "test")
    cfg = load_config("live")
    body = {"choices": [{"message": {"content": json.dumps({
        "difficulty": 0.2, "needs_retrieval": True, "needs_tool": False, "needs_vision": False, "risk": 0.9,
        "risk_category": "medical", "reasoning": "dose lookup in formulary"})}}],
        "usage": {"prompt_tokens": 420, "completion_tokens": 60}}

    class R:
        status_code, headers, text = 200, {}, ""

        def json(self):
            return body

    monkeypatch.setattr(providers.requests, "post", lambda *a, **k: R())
    e = ComplexityEstimator(cfg).estimate("What is the maximum daily dose of Zorvatin for adults?")
    assert e.source == "heuristic+llm" and e.risk_category == "medical" and e.needs_retrieval
    assert e.cost_usd == pytest.approx(cost_usd(cfg.estimator, 420, 60))
    assert "dose lookup in formulary" in e.reasoning
