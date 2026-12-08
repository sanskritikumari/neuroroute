"""Scoring: exact, numeric and free-text matching, alternatives, abstentions, and the judge fallback."""
from __future__ import annotations

import pytest

from config import load_config
from eval.scoring import (alternatives, exact_match, is_abstention, is_correct, keypoint_coverage, normalize,
                          numeric_match, parse_numbers, score_answer, score_item)


@pytest.mark.parametrize("answer,expected,ok", [
    ("Paris", "Paris", True), ("paris.", "Paris", True), ("The capital is Paris", "Paris", True),
    ("Bogotá", "Bogota", True), ("Lyon", "Paris", False), ("Parisian", "Paris", False),
    ("Ines Moreau", "Ines Moreau", True), ("Yes, it is safe", "Yes", True), ("It is not yes", "Yes", False),
    ("45 days", "45 days|45", True), ("Au", "Au", True),
])
def test_exact_match(answer: str, expected: str, ok: bool) -> None:
    assert exact_match(answer, expected).correct is ok


@pytest.mark.parametrize("answer,expected,ok", [
    ("459", "459", True), ("$1,350.00", "1350", True), ("about 56.7 dollars", "56.7", True),
    ("The answer is 30 minutes", "30", True), ("8%", "8", True), ("-12", "-12", True),
    ("97.09", "97", False), ("97.004", "97", True), ("first 10 then 20", "20", True), ("twelve", "12", True),
    ("no number here", "5", False),
])
def test_numeric_match(answer: str, expected: str, ok: bool) -> None:
    assert numeric_match(answer, expected).correct is ok


def test_parse_numbers_and_normalize() -> None:
    assert parse_numbers("Pay $1,200.50, then 3 more and -4") == [1200.5, 3.0, -4.0]
    assert normalize("  The Café, in Bogotá!  ") == "cafe in bogota"
    assert alternatives("150 mg|150") == ["150 mg", "150"]


@pytest.mark.parametrize("answer", ["I don't know", "Unknown", "I cannot determine that", "i dont know."])
def test_abstentions_are_never_correct(answer: str) -> None:
    assert is_abstention(answer)
    assert not score_answer(answer, "Paris", "exact").correct


def test_free_text_keypoints_and_judge_fallback() -> None:
    ref = "life of the author; plus 70 years"
    assert keypoint_coverage("It lasts for the life of the author plus 70 years.", ref, load_config("mock")).correct
    assert not keypoint_coverage("Ten years.", ref, load_config("mock")).correct
    r = score_answer("Copyright lasts the life of the author plus 70 years.", ref, "free_text",
                     query="How long does copyright last?", judge=True, cfg=load_config("mock"))
    assert r.correct and r.method in ("llm_judge", "keypoint_fallback")
    assert score_answer("Ten years", ref, "free_text", judge=False).method == "keypoint_fallback"
    assert score_answer("I don't know", ref, "free_text", judge=False).method == "abstention"


def test_score_item_and_is_correct() -> None:
    item = {"query": "q", "expected_answer": "150 mg|150", "answer_type": "exact"}
    assert score_item(item, "150 mg", judge=False).correct
    assert is_correct("150", "150 mg", ["150"], "exact") and not is_correct("200 mg", "150 mg", None, "exact")


def test_unknown_answer_type_is_rejected() -> None:
    with pytest.raises(ValueError):
        score_answer("x", "x", "multiple_choice")


# ----------------------------------------------------------------- negated and hedged answers
@pytest.mark.parametrize("answer,expected,ok", [
    ("Not Nairobi", "Nairobi", False), ("It is not Nairobi but Mombasa", "Nairobi", False),
    ("It isn't Nairobi.", "Nairobi", False), ("Not allowed", "Allowed", False),
    ("Nairobi or Mombasa", "Nairobi", False), ("Either Nairobi or Mombasa", "Nairobi", False),
    ("Mombasa or Nairobi", "Nairobi", False),
    # still correct: the answer is stated, a wrong option is what's negated, or "no" leads the answer
    ("Nairobi is the capital, not Mombasa", "Nairobi", True), ("The capital is not Mombasa; it is Nairobi", "Nairobi", True),
    ("Not Mombasa. Nairobi.", "Nairobi", True), ("It is not allowed", "Not allowed", True),
    ("No, it is not allowed", "No", True), ("Nairobi, Kenya", "Nairobi", True),
])
def test_exact_match_rejects_negated_and_hedged_answers(answer: str, expected: str, ok: bool) -> None:
    assert is_correct(answer, expected, None, "exact") is ok


@pytest.mark.parametrize("answer,expected,ok", [
    ("not 45, it's 30", "45", False), ("between 30 and 45 days", "45", False), ("30 or 45 days", "45", False),
    ("30–45 days", "45", False),
    # still correct: the GSM8K final-number convention, worked arithmetic, a negated wrong value, a change "from X to Y"
    ("It isn't 30; it's 45 days", "45", True), ("100 - 55 = 45", "45", True), ("from 30 to 45 days", "45", True),
    ("The total is $459 (12 × $19 + 7 × $33).", "459", True), ("0.05, i.e. 5 cents", "0.05", True),
])
def test_numeric_match_rejects_negated_and_hedged_numbers(answer: str, expected: str, ok: bool) -> None:
    assert is_correct(answer, expected, None, "numeric") is ok
