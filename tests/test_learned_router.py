"""router/learned.py, eval/tier_outcomes.py and the learned systems in the benchmark."""
import json

import numpy as np
import pandas as pd
import pytest

from config import load_config
from router.learned import LAMBDAS, LearnedRouter, curve, evaluate, fit

RUNGS = ["small", "rag_medium", "large", "multi_verify"]
COST = {"small": 0.0001, "rag_medium": 0.0003, "large": 0.0025, "multi_verify": 0.0035}


def synthetic(n=120, seed=0) -> pd.DataFrame:
    """Easy questions (low difficulty) are right on every rung; hard ones only on the expensive rungs."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        d = float(rng.uniform())
        for t in RUNGS:
            need = {"small": 0.35, "rag_medium": 0.6, "large": 0.85, "multi_verify": 1.01}[t]
            rows.append({"id": f"q{i}", "split": "dev" if i < n * 0.6 else "test", "rung": t, "correct": d < need,
                         "cost_usd": COST[t], "router_cost_usd": 0.00005, "f_difficulty": d,
                         "f_noise": float(rng.normal())})
    return pd.DataFrame(rows)


def test_learns_to_send_easy_questions_cheap_and_hard_ones_up():
    r = fit(synthetic(), budget_cost_per_1k=None)
    assert r.choose({"f_difficulty": 0.05, "f_noise": 0.0}, lam=2.0) == "small"
    assert r.choose({"f_difficulty": 0.95, "f_noise": 0.0}, lam=0.0) in ("large", "multi_verify")


def test_beats_every_single_rung_on_cost_at_equal_or_better_accuracy():
    o = synthetic()
    r = fit(o, budget_cost_per_1k=None)
    e = evaluate(r, o[o["split"] == "test"])
    top = o[(o["split"] == "test") & (o["rung"] == "multi_verify")]
    assert e["accuracy"] >= top["correct"].mean() - 0.05
    assert e["cost_per_1k_usd"] < (top["cost_usd"].mean() + 0.00005) * 1000


def test_lambda_respects_the_budget_from_cross_validation():
    o = synthetic()
    r = fit(o, budget_cost_per_1k=0.5)
    cv = {row["lambda"]: row for row in r.meta["cv"]}
    assert cv[r.lam]["cost_per_1k_usd"] <= 0.5
    assert r.meta["trained_on"] == "dev" and r.meta["n_dev"] == 72


def test_trains_on_dev_only():
    o = synthetic()
    o.loc[o["split"] == "test", "correct"] = ~o.loc[o["split"] == "test", "correct"]   # poison the test labels
    a, b = fit(synthetic(), budget_cost_per_1k=None), fit(o, budget_cost_per_1k=None)
    assert a.coef == b.coef and a.lam == b.lam
    with pytest.raises(ValueError):
        fit(o[o["split"] == "test"])


def test_saved_as_plain_json_and_reloads_identically(tmp_path):
    r = fit(synthetic(), budget_cost_per_1k=None)
    p = r.save(tmp_path / "m.json")
    json.loads(p.read_text())                                # plain JSON, nothing executable
    r2 = LearnedRouter.load(p)
    f = {"f_difficulty": 0.5, "f_noise": 1.0}
    assert r2.p_correct(f) == pytest.approx(r.p_correct(f)) and r2.choose(f) == r.choose(f)
    assert LearnedRouter.load(tmp_path / "none.json") is None


def test_curve_covers_every_lambda_and_marks_the_chosen_one():
    o = synthetic()
    r = fit(o, budget_cost_per_1k=None)
    c = curve(r, o, "test")
    assert list(c["lambda"]) == LAMBDAS and c["chosen"].sum() == 1
    assert c.iloc[0]["cost_per_1k_usd"] >= c.iloc[-1]["cost_per_1k_usd"]   # λ = 0 never spends less than the max λ


def test_pipeline_uses_the_tier_chooser_for_the_first_rung(tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    cfg = load_config("mock")
    nr = NeuroRoute(cfg, logger=RunLogger(tmp_path / "r.jsonl"))
    nr.tier_chooser = lambda q, est: "large"
    r = nr.run("What is the capital of Kenya?", log=False)
    assert r.steps[0]["tier"] == "large"
    nr.tier_chooser = lambda q, est: None                     # None: the rule-based graph builder decides
    assert nr.run("What is the capital of Kenya?", log=False).steps[0]["tier"] == "small"


def test_tier_outcomes_rows_and_features():
    from eval.run_benchmark import load_dataset
    from eval.tier_outcomes import tier_outcomes

    items = load_dataset(split="dev", limit=3)
    df = tier_outcomes(load_config("mock"), items, workers=1)
    assert len(df) == len(items) * 4 and set(df["rung"]) == set(RUNGS) and set(df["split"]) == {"dev"}
    assert {"f_difficulty", "f_risk", "f_rule_small", "correct", "cost_usd", "confidence"} <= set(df.columns)
    one = df[df["id"] == items[0]["id"]]
    assert one[[c for c in df.columns if c.startswith("f_")]].nunique().max() == 1   # features: per question


def test_committed_model_matches_the_committed_curve():
    """data/learned_router.json and results/learned_router_curve.csv come from the same training run."""
    from config import ROOT

    r = LearnedRouter.load()
    c = pd.read_csv(ROOT / "results" / "learned_router_curve.csv")
    assert r is not None and r.meta["trained_on"] == "dev"
    assert float(c.loc[c["chosen"], "lambda"].iloc[0]) == r.lam


def test_benchmark_refuses_a_model_from_another_mode(tmp_path, monkeypatch):
    from components import build_components
    from eval.baselines import build_systems
    import router.learned as L

    r = fit(synthetic(), budget_cost_per_1k=None, mode="live")
    p = r.save(tmp_path / "m.json")
    monkeypatch.setattr(L, "MODEL_FILE", p)
    monkeypatch.setattr(L.LearnedRouter, "load", classmethod(lambda cls, path=p: LearnedRouter(**json.loads(p.read_text()))))
    cfg = load_config("mock")
    with pytest.raises(SystemExit, match="trained in live mode"):
        build_systems(cfg, build_components(cfg), ["learned_router"])
