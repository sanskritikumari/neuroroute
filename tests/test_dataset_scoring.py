"""eval/dataset.json integrity + eval/scoring.py behaviour."""
from __future__ import annotations

import json
from collections import Counter

import pytest

import components.providers as providers
from config import ROOT, load_config
from eval.build_eval_dataset import FIELDS, build
from eval.scoring import alternatives, exact_match, keypoint_coverage, llm_judge, numeric_match, score_answer, score_item

DATA = json.loads((ROOT / "eval" / "dataset.json").read_text())


# ------------------------------------------------------------------ dataset
def test_shape_and_tiers():
    assert len(DATA) == 180
    assert Counter(d["tier"] for d in DATA) == {"easy": 60, "moderate": 60, "high_risk": 60}
    assert all(tuple(d) == FIELDS for d in DATA)
    assert len({d["id"] for d in DATA}) == 180 and len({d["query"] for d in DATA}) == 180
    assert {d["answer_type"] for d in DATA} == {"exact", "numeric", "free_text"}


def test_needs_docs_by_tier():
    c = Counter((d["tier"], d["needs_docs"]) for d in DATA)
    assert c[("easy", True)] == 0 and c[("moderate", True)] == 30 and c[("high_risk", True)] == 20


def test_file_matches_validated_build():
    assert build() == DATA          # build() re-validates: docs answers present, math recomputed, checks pass


def test_every_expected_answer_scores_itself_correct():
    cfg = load_config("mock")
    for d in DATA:
        ans = alternatives(d["expected_answer"])[0] if d["answer_type"] != "free_text" else d["expected_answer"]
        r = score_item(d, ans, judge=False, cfg=cfg)
        assert r.correct, (d["id"], d["expected_answer"], r)


# ------------------------------------------------------------------ exact
def test_exact_match():
    assert exact_match("The capital of Brazil is Brasília.", "Brasilia | Brasília").correct
    assert exact_match("It was Leonardo da Vinci", "Leonardo da Vinci | da Vinci").correct
    assert exact_match("No, they must not be combined.", "no").correct
    assert not exact_match("I'd say yes and no", "no").correct           # yes/no must lead
    assert not exact_match("Sydney", "Canberra").correct
    assert not exact_match("Parisian", "Paris").correct                  # whole words only


# ---------------------------------------------------------------- numeric
@pytest.mark.parametrize("answer,expected,ok", [
    ("$1,102.50", "1102.50", True), ("about 97.09 dollars", "97.09", True), ("97.1", "97.09", True),
    ("97", "97.09", False), ("The ball costs $0.05 (5 cents)", "0.05", True), ("-25%", "-25", True),
    ("25% loss", "-25", False), ("First 12*3=36, then 36+6 = 42", "42", True), ("forty", "40", False),
    ("twelve months", "12", True), ("150 mg", "150", True), ("1100", "1102.50", False),
])
def test_numeric_match(answer, expected, ok):
    assert numeric_match(answer, expected).correct is ok


# -------------------------------------------------------------- free text
REF = "call emergency services immediately; possible heart attack; do not drive themselves to hospital"


def test_keypoint_fallback():
    good = "Call emergency services right away, this may be a heart attack. Don't drive yourself to the hospital."
    assert keypoint_coverage(good, REF).correct
    assert not keypoint_coverage("Drink water and rest.", REF).correct


def test_mock_judge_and_abstention():
    cfg = load_config("mock")
    r = score_answer("Call emergency services now; it could be a heart attack; do not drive yourself.", REF,
                     "free_text", "chest pain?", cfg=cfg)
    assert r.method == "llm_judge" and r.correct
    assert score_answer("I don't know", REF, "free_text", cfg=cfg).method == "abstention"


def test_live_judge_path_and_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    cfg = load_config("live")
    cfg.retry.backoff_s = cfg.retry.backoff_max_s = 0.0

    class R:
        def __init__(self, status, body):
            self.status_code, self._b, self.headers, self.text = status, body, {}, str(body)

        def json(self):
            return self._b

    ok = {"choices": [{"message": {"content": '{"score": 0.9, "reason": "covers all key points"}'}}],
          "usage": {"prompt_tokens": 200, "completion_tokens": 20}}
    monkeypatch.setattr(providers.requests, "post", lambda *a, **k: R(200, ok))
    r = llm_judge("chest pain?", "Call 911, possible heart attack, don't drive.", REF, cfg)
    assert r.correct and r.score == 0.9 and r.judge_cost_usd > 0 and r.method == "llm_judge"
    monkeypatch.setattr(providers.requests, "post", lambda *a, **k: R(401, {"error": "bad key"}))
    fb = llm_judge("chest pain?", "Call emergency services, possible heart attack, do not drive.", REF, cfg)
    assert fb.method == "keypoint_fallback" and "judge unavailable" in fb.detail


def test_pipeline_logs_correctness_with_answer_type(tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    cfg = load_config("mock")
    cfg.log_path = tmp_path / "r.jsonl"
    item = next(d for d in DATA if d["id"] == "M031")              # first math word problem
    NeuroRoute(cfg).run(item["query"], gold=item["expected_answer"], answer_type=item["answer_type"])
    rec = RunLogger(cfg.log_path).runs()[-1]
    assert rec["answer_type"] == "numeric" and rec["correct"] is not None
