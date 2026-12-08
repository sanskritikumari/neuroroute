"""Escalation: low confidence moves up exactly one tier; budget exhaustion (and the other stop rules) stop it."""
from __future__ import annotations

import pytest

from config import load_config
from escalation import EscalationPolicy
from router.budget import Budget
from router.estimator import Estimate

LADDER = ["small", "rag_medium", "large", "multi_verify"]


def low_risk() -> Estimate:
    """An ordinary, harmless question (no high-risk rule involved)."""
    return Estimate(0.3, False, False, False, 0.1, "none", "test", p_retrieval=0.2)


def roomy() -> Budget:
    """A budget with plenty of room, so only confidence decides."""
    return Budget(max_cost_usd=1.0, max_latency_ms=1e6, max_escalation_steps=4, absolute_max_cost_usd=1.0,
                  absolute_max_latency_ms=1e6)


@pytest.fixture(scope="module")
def policy() -> EscalationPolicy:
    return EscalationPolicy(load_config("mock"))


@pytest.mark.parametrize("i", range(len(LADDER) - 1))
def test_low_confidence_moves_up_exactly_one_tier(policy: EscalationPolicy, i: int) -> None:
    d, g = policy.decide(query="q", estimate=low_risk(), tier=LADDER[i], confidence=0.2, budget=roomy(),
                         steps_done=i, budget_exhausted=False)
    assert d.escalate and d.to_tier == LADDER[i + 1] and d.trigger == "low_confidence" and g is not None
    assert "confidence 0.20 <" in d.reason


def test_confident_answer_stops(policy: EscalationPolicy) -> None:
    d, g = policy.decide(query="q", estimate=low_risk(), tier="small", confidence=0.99, budget=roomy(),
                         steps_done=0, budget_exhausted=False)
    assert not d.escalate and d.stop_reason == "confident" and g is None


def test_budget_exhaustion_stops_escalation(policy: EscalationPolicy) -> None:
    d, _ = policy.decide(query="q", estimate=low_risk(), tier="small", confidence=0.2, budget=roomy(),
                         steps_done=0, budget_exhausted=True)
    assert not d.escalate and d.stop_reason == "budget_exhausted"


def test_hard_stopped_budget_stops_escalation(policy: EscalationPolicy) -> None:
    b = roomy()
    b.stopped = "cost limit reached"
    d, _ = policy.decide(query="q", estimate=low_risk(), tier="small", confidence=0.2, budget=b, steps_done=0,
                         budget_exhausted=False)
    assert not d.escalate and d.stop_reason == "budget_exhausted"


def test_next_tier_that_does_not_fit_the_budget_stops(policy: EscalationPolicy) -> None:
    tiny = Budget(max_cost_usd=1e-7, max_latency_ms=1e6, max_escalation_steps=4)
    d, _ = policy.decide(query="q", estimate=low_risk(), tier="small", confidence=0.2, budget=tiny, steps_done=0,
                         budget_exhausted=False)
    assert not d.escalate and d.stop_reason == "budget_exhausted" and "doesn't fit" in d.reason


def test_max_steps_and_top_tier_stop(policy: EscalationPolicy) -> None:
    b = Budget(max_cost_usd=1.0, max_latency_ms=1e6, max_escalation_steps=1, absolute_max_cost_usd=1.0)
    d, _ = policy.decide(query="q", estimate=low_risk(), tier="rag_medium", confidence=0.2, budget=b, steps_done=1,
                         budget_exhausted=False)
    assert d.stop_reason == "max_steps"
    d, _ = policy.decide(query="q", estimate=low_risk(), tier="multi_verify", confidence=0.2, budget=roomy(),
                         steps_done=1, budget_exhausted=False)
    assert d.stop_reason == "top_tier"
