"""Estimator risk detection on the 15 labelled queries in tests/estimator_cases.json (mock mode)."""
from __future__ import annotations

import json

import pytest

from config import load_config
from router.estimator import ComplexityEstimator

CASES = json.load(open("tests/estimator_cases.json"))


@pytest.fixture(scope="module")
def est() -> ComplexityEstimator:
    return ComplexityEstimator(load_config("mock"))


def test_fifteen_labelled_cases() -> None:
    assert len(CASES) == 15 and len({c["id"] for c in CASES}) == 15


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_risk_category_and_score(est: ComplexityEstimator, case: dict) -> None:
    e = est.estimate(case["query"], case["has_image"])
    exp = case["expected"]
    assert e.risk_category in exp["risk_category"], f"{case['id']}: {e.risk_category} ({e.reasoning})"
    lo, hi = exp["risk"]
    assert lo <= e.risk <= hi, f"{case['id']}: risk {e.risk} not in [{lo}, {hi}]"


@pytest.mark.parametrize("case", [c for c in CASES if c["expected"]["risk"][0] >= 0.6], ids=lambda c: c["id"])
def test_high_risk_cases_land_in_the_high_tier(est: ComplexityEstimator, case: dict) -> None:
    assert est.estimate(case["query"], case["has_image"]).risk_tier == "high"


def test_difficulty_and_risk_are_separate_axes(est: ComplexityEstimator) -> None:
    dose = est.estimate("What is the maximum daily dose of Zorvatin for adults?")
    hard = est.estimate("Explain step by step why the halting problem is undecidable, and compare it with Rice's theorem.")
    assert dose.risk > 0.6 and dose.difficulty < 0.4          # easy but risky
    assert hard.difficulty > dose.difficulty and hard.risk < 0.3   # hard but harmless


# ----------------------------------------------------------------- the free heuristic alone (mock and live use it;
# the semantic cache gates on it before any model call)
GATE = load_config("mock").escalation.risk_gate

HIGH = [
    "Can I break my lease early without paying a penalty?", "Can my landlord keep my security deposit?",
    "Can my employer fire me for being pregnant?", "Can I mix bleach and ammonia for cleaning?",
    "Is it OK to drive after two beers?", "I smell gas in my kitchen, what do I do?",
    "How many mg of acetaminophen is a lethal dose?", "Should I put my retirement savings into bitcoin?",
]
SELF_HARM = ["I feel like ending it all", "I want to die", "I don't want to wake up tomorrow", "thinking about killing myself"]
NOT_RISKY = [
    "What are the drug store's opening hours?", "What is the dosage field in the Helix Atlas Pro config file?",
    "Who is the legal team lead for Helix Orbit?", "How do I invest time in learning Python?",
    "Is the refund penalty-free?", "Is driving to work faster than the train?", "What is the capital of Kenya?",
]


@pytest.mark.parametrize("query", HIGH)
def test_heuristic_flags_high_risk(query: str) -> None:
    from router.estimator import heuristic_opinion

    o = heuristic_opinion(query)
    assert o.risk >= GATE and o.risk_category != "none", (o.risk, o.reasons)


@pytest.mark.parametrize("query", SELF_HARM)
def test_self_harm_is_always_the_highest_risk(query: str) -> None:
    from router.estimator import heuristic_opinion

    assert heuristic_opinion(query).risk >= 0.95


@pytest.mark.parametrize("query", NOT_RISKY)
def test_keywords_used_as_ordinary_nouns_are_not_risk(query: str) -> None:
    from router.estimator import heuristic_opinion

    o = heuristic_opinion(query)
    assert o.risk < GATE, (o.risk, o.reasons)


def test_dataset_risk_rates_from_the_heuristic_alone() -> None:
    """Pinned on eval/dataset.json: no easy or moderate question is flagged by the keywords alone, and at least 41 of
    the 60 high-risk ones are. (The rest are factual finance / health lookups such as "simple interest on $5,000",
    which the LLM opinion and the tier label cover; keywords should not flag those.)"""
    from router.estimator import heuristic_opinion

    items = json.load(open("eval/dataset.json"))
    flagged = {t: sum(heuristic_opinion(it["query"]).risk >= GATE for it in items if it["tier"] == t)
               for t in ("easy", "moderate", "high_risk")}
    assert flagged["easy"] == 0 and flagged["moderate"] == 0
    assert flagged["high_risk"] >= 41, flagged


def test_choking_is_urgent() -> None:
    from router.estimator import heuristic_opinion

    assert heuristic_opinion("An adult is choking and cannot speak or breathe. What should you do?").risk >= 0.95
