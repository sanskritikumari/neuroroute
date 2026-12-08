"""confidence.py tests: individual signals, weighted average with missing signals,
cheap-first self-consistency policy, budget gating and executor integration."""
from __future__ import annotations

from dataclasses import replace

import pytest

from components.base import make_result
from config import load_config
from confidence import ConfidenceScorer, Embedder, agreement, grounding_score, short_match
from executor import Executor
from router.budget import Budget
from router.estimator import Estimate
from router.graph_builder import GraphBuilder

CHUNKS = [{"id": "1", "text": "The maximum daily dose of Zorvatin for adults is 150 mg.", "source": "z.md",
           "similarity": 0.8}]


class Sampler:
    """Fake answering component returning scripted samples."""

    def __init__(self, answers, usd=0.0001, ms=300.0):
        self.answers, self.usd, self.ms, self.calls = list(answers), usd, ms, []

    def run(self, query, context=None):
        self.calls.append(dict(context or {}))
        a = self.answers[(len(self.calls) - 1) % len(self.answers)]
        return make_result("small_llm", a, self.ms, 50, 10, self.usd, model="s", self_confidence=0.8)


@pytest.fixture
def cfg(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "runs.jsonl"
    c.confidence = replace(c.confidence, embedding_backend="tfidf")
    return c


def scorer(cfg, answers=("Nairobi",)):
    return ConfidenceScorer(cfg, {"small_llm": Sampler(answers), "large_llm": Sampler(answers)})


# ------------------------------------------------------------ agreement
def test_short_answer_agreement(cfg):
    assert short_match("45 days", "45") and short_match("Paris.", "paris") and not short_match("450", "45")
    assert agreement("150 mg", ["150 mg", "150", "200 mg"], cfg)[0] == pytest.approx(2 / 3)
    assert agreement("Nairobi", ["I don't know", "Nairobi"], cfg)[0] == 0.5          # abstentions don't agree


def test_long_answer_uses_embeddings(cfg):
    ans = "The halting problem is undecidable because a diagonal argument shows no program can decide halting."
    para = ["No program can decide halting for every program; a diagonal argument shows the halting problem is undecidable."] * 3
    other = ["Bananas are a good source of potassium and grow in tropical climates around the world."] * 3
    hi, method, _ = agreement(ans, para, cfg, Embedder("tfidf"))
    lo, _, _ = agreement(ans, other, cfg, Embedder("tfidf"))
    assert method.startswith("embedding") and hi > lo + 0.2


# ------------------------------------------------------------ grounding
def test_grounding():
    assert grounding_score("150 mg", CHUNKS, None)[0] > 0.9
    assert grounding_score("400 mg", CHUNKS, None)[0] < 0.5                          # number not in evidence
    assert grounding_score("yes", CHUNKS, None) is None                              # can't ground yes/no
    assert grounding_score("150 mg", None, None) is None                             # no RAG
    assert grounding_score("49178", None, {"value": "49178"})[0] == 1.0
    assert grounding_score("49000", None, {"value": "49178"})[0] < 0.2


# ------------------------------------------------------- weighted average
def test_missing_signals_are_skipped_not_zeroed(cfg):
    r = scorer(cfg).score("dose?", "150 mg", verifier={"verified_answer": "150 mg", "score": 0.9, "verdict": "correct"},
                          mode="never")
    avail = {k for k, v in r.signals.items() if v.available}
    assert avail == {"verifier"} and r.score == pytest.approx(0.9)


def test_no_signals_and_abstention(cfg):
    assert scorer(cfg).score("q", "Paris", mode="never").score == cfg.confidence.no_signal_score
    r = scorer(cfg).score("q", "I don't know", self_reported=0.95, mode="always", model_component="small_llm")
    assert r.abstention and r.score <= cfg.confidence.abstention_cap and not r.self_consistency_computed


def test_verifier_only_counts_for_the_answer_it_judged(cfg):
    v = {"verified_answer": "400 mg", "score": 0.1, "verdict": "incorrect"}
    r = scorer(cfg).score("dose?", "150 mg", verifier=v, mode="never")
    assert not r.signals["verifier"].available


def test_weights_are_configurable(cfg):
    c = load_config("mock")
    c.confidence = replace(c.confidence, weights={**c.confidence.weights, "grounding": 0.0})
    r = ConfidenceScorer(c).score("dose?", "150 mg", chunks=CHUNKS, mode="never")
    assert not r.signals["grounding"].available


# ------------------------------------------------- self-consistency policy
def test_conclusive_cheap_signals_skip_self_consistency(cfg):
    s = scorer(cfg)
    r = s.score("dose?", "150 mg", model_component="small_llm", chunks=CHUNKS, self_reported=0.9,
                verifier={"verified_answer": "150 mg", "score": 0.95, "verdict": "correct"})
    assert not r.self_consistency_computed and "conclusive" in r.reason and s.components["small_llm"].calls == []
    assert r.extra_cost_usd == 0


def test_inconclusive_runs_self_consistency_and_counts_cost(cfg):
    s = scorer(cfg, answers=("Nairobi", "Nairobi", "Mombasa"))
    r = s.score("Capital of Kenya?", "Nairobi", model_component="small_llm", self_reported=0.8)
    calls = s.components["small_llm"].calls
    assert r.self_consistency_computed and len(calls) == cfg.confidence.n_samples
    assert all(c["temperature"] == cfg.confidence.sample_temperature for c in calls)
    assert r.signals["self_consistency"].value == pytest.approx(2 / 3)
    assert r.extra_cost_usd == pytest.approx(3 * 0.0001) and r.extra_latency_ms == pytest.approx(300)   # parallel


def test_disagreeing_cheap_signals_are_inconclusive(cfg):
    s = scorer(cfg)
    r = s.score("dose?", "150 mg", model_component="small_llm", chunks=CHUNKS, self_reported=0.9,
                verifier={"verified_answer": "150 mg", "score": 0.05, "verdict": "incorrect"})
    assert r.self_consistency_computed and "disagree" in r.reason


def test_modes_never_and_always(cfg):
    s = scorer(cfg)
    assert not s.score("q", "Nairobi", model_component="small_llm", mode="never").self_consistency_computed
    r = s.score("dose?", "150 mg", model_component="small_llm", chunks=CHUNKS, mode="always",
                verifier={"verified_answer": "150 mg", "score": 0.95, "verdict": "correct"})
    assert r.self_consistency_computed


def test_self_consistency_respects_budget(cfg):
    s = scorer(cfg)
    r = s.score("q", "Nairobi", model_component="small_llm", budget=Budget(0.0000001, 10, 0))
    assert not r.self_consistency_computed and "budget" in r.reason and s.components["small_llm"].calls == []


# ---------------------------------------------------------- integration
def test_executor_adds_self_consistency_to_trace_and_totals(cfg):
    small = Sampler(["Nairobi"], usd=0.0001, ms=300)
    est = Estimate(0.1, False, False, False, 0.05, "none", "t", latency_ms=1.0, cost_usd=0.0)
    g = GraphBuilder(cfg).build("What is the capital of Kenya?", est)
    r = Executor(cfg, {"small_llm": small}).run(g, log=False)
    sc = [t for t in r.trace if t.node_id == "self_consistency"]
    assert len(sc) == 1 and sc[0].role == "confidence" and len(small.calls) == 1 + cfg.confidence.n_samples
    assert r.total_cost_usd == pytest.approx(0.0001 * 4) and r.total_latency_ms == pytest.approx(1 + 300 + 300)
    assert r.confidence_detail["signals"]["self_consistency"]["value"] == 1.0 and r.path == ["small_llm"]


def test_mock_end_to_end(cfg):
    from router.estimator import ComplexityEstimator

    q = "What is the maximum daily dose of Zorvatin for adults?"
    r = Executor(cfg).run(GraphBuilder(cfg).build(q, ComplexityEstimator(cfg).estimate(q)), log=False)
    sig = r.confidence_detail["signals"]
    assert r.answer == "150 mg" and sig["verifier"]["available"] and sig["grounding"]["available"]
    assert 0 <= r.confidence <= 1
