"""router/bandit.py and scripts/bandit_regret.py: the contextual bandit and its regret replay."""
import json

import numpy as np
import pandas as pd
import pytest

from router.bandit import RUNGS, BanditRouter

COST = {"small": 0.0001, "rag_medium": 0.0003, "large": 0.0025, "multi_verify": 0.0035}


def world(d: float, rung: str) -> bool:
    """Easy questions are right on every rung, hard ones only on the expensive rungs."""
    return d < {"small": 0.35, "rag_medium": 0.6, "large": 0.85, "multi_verify": 1.01}[rung]


@pytest.mark.parametrize("algo", ["linucb", "ts"])
def test_learns_context_dependent_choices(algo):
    b = BanditRouter(["f_difficulty"], COST, mu=0.2, algo=algo, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        d = float(rng.uniform())
        t = b.choose({"f_difficulty": d})
        b.update({"f_difficulty": d}, t, world(d, t), COST[t])
    picks_easy = [b.choose({"f_difficulty": 0.1}) for _ in range(20)]
    picks_hard = [b.choose({"f_difficulty": 0.95}) for _ in range(20)]
    assert max(set(picks_easy), key=picks_easy.count) in ("small", "rag_medium")
    assert max(set(picks_hard), key=picks_hard.count) == "multi_verify"


def test_reward_trades_correctness_for_cost():
    b = BanditRouter(["f"], COST, mu=0.2)
    assert b.reward(True, 0.0) == 1.0
    assert b.reward(True, COST["multi_verify"]) == pytest.approx(0.8)
    assert b.reward(False, COST["small"]) < 0


def test_state_round_trips_as_plain_json(tmp_path):
    b = BanditRouter(["f"], COST)
    b.update({"f": 0.3}, "large", True, 0.002)
    p = b.save(tmp_path / "s.json")
    json.loads(p.read_text())
    b2 = BanditRouter.load(p)
    assert b2.n["large"] == 1 and np.allclose(b2.A["large"], b.A["large"]) and b2.scores({"f": 0.3}) == b.scores({"f": 0.3})
    assert BanditRouter.load(tmp_path / "missing.json") is None


def test_pipeline_bandit_picks_the_first_rung_and_learns_from_labelled_runs(tmp_path):
    from config import load_config
    from logger import RunLogger
    from pipeline import NeuroRoute

    cfg = load_config("mock")
    nr = NeuroRoute(cfg, logger=RunLogger(tmp_path / "r.jsonl"))
    from eval.tier_outcomes import RULE_RUNGS

    feats = ["f_difficulty", "f_risk"] + [f"f_rule_{t}" for t in RULE_RUNGS]
    nr.bandit = BanditRouter(feats, COST, alpha=0.0)
    nr.bandit.b["large"][-1] = 5.0                     # make "large" the clear favourite
    r = nr.run("What is the capital of Kenya?", log=False, gold="Nairobi")
    assert r.steps[0]["tier"] == "large" and nr.bandit.n["large"] == 1
    nr.run("What is the capital of Kenya?", log=False)  # no gold: nothing to learn from
    assert sum(nr.bandit.n.values()) == 1


def test_regret_replay_on_a_toy_table():
    from scripts.bandit_regret import run

    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        d = float(rng.uniform())
        for t in RUNGS:
            rows.append({"id": f"q{i}", "rung": t, "correct": world(d, t), "cost_usd": COST[t], "f_difficulty": d,
                         **{f"f_rule_{x}": float(x == "small") for x in RUNGS}})
    curves, summary = run(pd.DataFrame(rows), streams=3, length=300)
    final = summary["final_regret"]
    assert set(final) >= {"LinUCB", "Thompson sampling", "random", "rule-based router", "best fixed rung (hindsight)"}
    assert final["LinUCB"] < final["random"]
    assert (curves.groupby("policy")["regret_mean"].diff().dropna() >= -1e-9).all()     # regret never decreases
    assert summary["stream_length"] == 300 and summary["with_replacement"]


def test_committed_regret_results_are_consistent():
    from config import ROOT

    s = json.loads((ROOT / "results" / "bandit_regret.json").read_text())
    c = pd.read_csv(ROOT / "results" / "bandit_regret.csv")
    assert int(c["t"].max()) == s["stream_length"] and s["simulated"] is True
    assert s["final_regret"]["LinUCB"] < s["final_regret"]["random"]
