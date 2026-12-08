"""logger.py + router/optimizer.py tests."""
from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest

from config import apply_learned_thresholds, load_config
from eval.scoring import is_correct
from logger import REQUIRED, RunLogger
from pipeline import NeuroRoute
from router.estimator import ComplexityEstimator
from router.optimizer import ThresholdOptimizer, cheap_points, loss


@pytest.fixture
def cfg(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "runs.jsonl"
    c.estimator_cfg = replace(c.estimator_cfg, call_llm="never")
    c.optimizer = replace(c.optimizer, thresholds_file=tmp_path / "th.json", history_file=tmp_path / "hist.jsonl",
                          every_n=10, min_samples=5)
    return c


def run_record(i, risk="low", conf=0.6, correct=True, escalated=True):
    """Minimal labelled run record, as written by logger.record_from_result."""
    return {"type": "run", "query_id": f"q{i}", "timestamp": time.time(), "query": "q", "answer": "a", "path": ["small_llm"],
            "models_used": ["m"], "confidence": conf, "latency_ms": 1.0, "cost_usd": 1e-5, "escalated": escalated,
            "risk": risk, "steps": [{"step": 0, "tier": "small", "answer": "a", "confidence": conf, "correct": correct}],
            "correct": correct, "gold": "a"}


# ------------------------------------------------------------------ scoring
def test_is_correct():
    assert is_correct("The refund window is 45 days.", "45 days") and is_correct("45", "45 days") is False
    assert is_correct("150 mg", "150 mg") and is_correct("1284.5", "1284.50") and not is_correct("145 days", "45 days")
    assert is_correct("No, never combine them.", "no") and not is_correct("I don't know", "Nairobi")


# ------------------------------------------------------------------- logger
def test_log_result_contains_everything(cfg):
    nr = NeuroRoute(cfg)
    r = nr.run("What is the maximum daily dose of Zorvatin for adults?", gold="150 mg")
    rec = RunLogger(cfg.log_path).runs()[-1]
    for k in (*REQUIRED, "scores", "graph", "confidence", "confidence_signals", "escalations", "steps", "correct",
              "gold", "thresholds_used", "trace"):
        assert k in rec, k
    assert rec["scores"]["risk_category"] == "medical" and rec["graph"]["initial_signature"]
    assert rec["correct"] is True and r.correct is True and all(s["correct"] is not None for s in rec["steps"])
    assert rec["thresholds_used"]["high"] == cfg.thresholds.accept["high"]


def test_labels_can_arrive_later(cfg):
    nr = NeuroRoute(cfg)
    r = nr.run("What is the capital of Kenya?")
    lg = RunLogger(cfg.log_path)
    assert lg.runs()[-1]["correct"] is None and lg.runs(labelled_only=True) == []
    lg.label(r.query_id, gold="Nairobi")
    run = lg.runs(labelled_only=True)[-1]
    assert run["correct"] is True and run["steps"][0]["correct"] is True
    assert "correct" in lg.dataframe().columns


# ---------------------------------------------------------------- optimizer
def write(cfg, records):
    lg = RunLogger(cfg.log_path)
    for r in records:
        lg.log(r)
    return lg


def test_unnecessary_escalations_lower_the_threshold(cfg):
    lg = write(cfg, [run_record(i, conf=0.6, correct=True) for i in range(20)])   # right, but below 0.70
    before = cfg.thresholds.accept["low"]
    rows = {r.tier: r for r in ThresholdOptimizer(cfg, lg).update()}
    low = rows["low"]
    assert low.after < before and low.unnecessary_escalations == 20 and "lowered" in low.note
    assert before - low.after <= cfg.optimizer.max_step + 1e-9                     # bounded step


def test_confident_wrong_answers_raise_the_threshold(cfg):
    lg = write(cfg, [run_record(i, risk="medium", conf=0.85, correct=False, escalated=False) for i in range(20)])
    before = cfg.thresholds.accept["medium"]
    row = {r.tier: r for r in ThresholdOptimizer(cfg, lg).update()}["medium"]
    assert row.after > before and row.confident_wrong == 20 and "raised" in row.note


def test_balanced_evidence_finds_the_separating_threshold(cfg):
    recs = [run_record(i, conf=0.55, correct=False) for i in range(10)] + \
           [run_record(100 + i, conf=0.65, correct=True) for i in range(10)]
    opt = ThresholdOptimizer(cfg, write(cfg, recs))
    tgt, _ = opt.target("low", cheap_points(RunLogger(cfg.log_path).runs(labelled_only=True))["low"])
    assert 0.55 < tgt <= 0.65                                                       # accepts the right, escalates the wrong


def test_error_cost_depends_on_risk(cfg):
    pts = [(0.9, False)] + [(0.85, True)] * 10
    o = cfg.optimizer
    assert loss(pts, 0.5, o.error_cost["high"], 1) > loss(pts, 0.5, o.error_cost["low"], 1)


def test_too_few_samples_leave_tier_unchanged(cfg):
    lg = write(cfg, [run_record(i, risk="high", conf=0.6, correct=True) for i in range(3)])
    row = {r.tier: r for r in ThresholdOptimizer(cfg, lg).update()}["high"]
    assert row.after == row.before and "unchanged" in row.note


def test_bounds_are_respected(cfg):
    cfg.optimizer = replace(cfg.optimizer, max_step=1.0, learning_rate=1.0,
                            bounds={**cfg.optimizer.bounds, "low": (0.60, 0.95)})
    lg = write(cfg, [run_record(i, conf=0.3, correct=True) for i in range(30)])     # pulls low down hard
    row = {r.tier: r for r in ThresholdOptimizer(cfg, lg).update()}["low"]
    assert row.after >= 0.60 and row.target >= 0.60                              # targets come from the bounded grid
    cfg.thresholds.accept["low"] = 0.99                                           # hand-set outside the bounds
    lg.log(run_record(500, conf=0.97, correct=True))
    row = {r.tier: r for r in ThresholdOptimizer(cfg, lg).update()}["low"]
    assert row.after <= 0.95                                                      # clamped back inside


def test_every_n_trigger_and_unlabelled_ignored(cfg):
    lg = RunLogger(cfg.log_path)
    opt = ThresholdOptimizer(cfg, lg)
    for i in range(9):
        lg.log(run_record(i))
    lg.log({**run_record(99), "correct": None, "steps": [{"confidence": 0.6, "correct": None}]})   # unlabelled
    assert opt.maybe_update() is None                                                # 9 labelled < 10
    lg.log(run_record(10))
    assert opt.maybe_update() is not None and opt.maybe_update() is None             # fires once per N


def test_saved_json_and_history(cfg):
    lg = write(cfg, [run_record(i, conf=0.6, correct=True) for i in range(20)])
    opt = ThresholdOptimizer(cfg, lg)
    opt.update()
    opt.update()
    saved = json.loads(cfg.optimizer.thresholds_file.read_text())
    assert saved["thresholds"]["low"] == cfg.thresholds.accept["low"] and saved["updates"] == 2
    h = opt.history()
    low = h[h.tier == "low"].sort_values("update_id")
    assert list(low.update_id) == [1, 2] and low.iloc[1]["before"] == low.iloc[0]["after"]   # chained before/after
    fresh = load_config("mock")
    assert apply_learned_thresholds(fresh, cfg.optimizer.thresholds_file)
    assert fresh.thresholds.accept["low"] == saved["thresholds"]["low"]                  # loaded at startup


def test_pipeline_triggers_optimizer_with_gold(cfg):
    cfg.optimizer = replace(cfg.optimizer, every_n=5, min_samples=3)
    nr = NeuroRoute(cfg, estimator=ComplexityEstimator(cfg))
    updates = [nr.run(q, gold=g).optimizer_update for q, g in
               [("What is the capital of Kenya?", "Nairobi"), ("What is 12 + 7?", "19"),
                ("What is the capital of Japan?", "Tokyo"), ("What is the capital of Peru?", "Lima"),
                ("What is the capital of France?", "Paris")]]
    assert updates[:4] == [None] * 4 and updates[4] is not None
    assert cfg.optimizer.history_file.exists() and cfg.optimizer.thresholds_file.exists()


def test_threshold_plot(cfg, tmp_path):
    from eval.plots import plot_thresholds

    lg = write(cfg, [run_record(i, conf=0.6, correct=True) for i in range(20)])
    opt = ThresholdOptimizer(cfg, lg)
    opt.update()
    opt.update()
    out = plot_thresholds(cfg.optimizer.history_file, tmp_path / "t.png")
    assert out.exists() and out.stat().st_size > 10_000
