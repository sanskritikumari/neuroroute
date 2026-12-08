"""Contextual bandit for the self-optimizing loop: learns, query by query, which rung to try first.

The threshold optimizer (router/optimizer.py) tunes *when to stop*. The bandit learns *where to start*, online,
from the same labelled feedback, without a training phase:

    context x      the estimator's features for the query (eval/tier_outcomes.features), plus a bias term
    arms           the escalation ladder's rungs: small, rag_medium, large, multi_verify
    reward         correct − μ · cost / cost_ref       (μ trades accuracy for money, like the learned router's λ)
    policy         LinUCB (disjoint linear models, one per arm): pick argmax θ_aᵀx + α √(xᵀA_a⁻¹x),
                   or linear Thompson sampling (``algo="ts"``): sample θ̃_a ~ N(θ_a, v² A_a⁻¹), pick argmax θ̃_aᵀx

Feedback is the first attempt's outcome: whether the rung it picked answered correctly, and what that attempt
cost. In NeuroRoute (``pipeline.NeuroRoute.bandit``) the bandit picks the first rung, escalation still runs as
usual, and when a gold answer is given the bandit is updated with the first step's result. The state is plain JSON
(``save`` / ``load``): A and b per arm, nothing executable.

scripts/bandit_regret.py replays shuffled query streams against eval/tier_outcomes.py's table, where every rung's
outcome is known for every question, so the regret against the best rung per query is exact.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = ROOT / "data" / "bandit_state.json"
RUNGS = ("small", "rag_medium", "large", "multi_verify")


@dataclass
class BanditRouter:
    """Disjoint LinUCB / linear Thompson sampling over the ladder's rungs."""
    feature_names: list
    cost: dict                                   # rung -> expected cost per query (USD), for the reward
    mu: float = 0.2                              # cost weight in the reward
    alpha: float = 0.5                           # LinUCB exploration width
    algo: str = "linucb"                         # linucb | ts
    reg: float = 1.0                             # ridge prior: A starts at reg · I
    v: float = 0.25                              # Thompson sampling: posterior scale
    seed: int = 0
    rungs: list = field(default_factory=lambda: list(RUNGS))
    A: dict = field(default_factory=dict)        # rung -> d×d (as nested lists when saved)
    b: dict = field(default_factory=dict)        # rung -> d
    n: dict = field(default_factory=dict)        # rung -> pulls

    def __post_init__(self) -> None:
        d = len(self.feature_names) + 1
        for t in self.rungs:
            self.A[t] = np.array(self.A[t], dtype=float) if t in self.A else self.reg * np.eye(d)
            self.b[t] = np.array(self.b[t], dtype=float) if t in self.b else np.zeros(d)
            self.n[t] = int(self.n.get(t, 0))
        self._rng = np.random.default_rng(self.seed)
        self.cost_ref = max(self.cost.values()) or 1.0

    # ------------------------------------------------------------ the policy
    def x(self, feats: dict) -> np.ndarray:
        """Context vector: the named features (missing ones are 0) and a bias term."""
        return np.append([float(feats.get(f, 0.0)) for f in self.feature_names], 1.0)

    def reward(self, correct: bool, cost_usd: float) -> float:
        """correct − μ · cost / cost_ref."""
        return float(correct) - self.mu * cost_usd / self.cost_ref

    def scores(self, feats: dict) -> dict:
        """rung -> the score the policy ranks by (UCB, or a posterior sample for Thompson sampling)."""
        x = self.x(feats)
        out = {}
        for t in self.rungs:
            Ainv = np.linalg.inv(self.A[t])
            theta = Ainv @ self.b[t]
            if self.algo == "ts":
                th = self._rng.multivariate_normal(theta, self.v ** 2 * Ainv)
                out[t] = float(th @ x)
            else:
                out[t] = float(theta @ x + self.alpha * np.sqrt(x @ Ainv @ x))
        return out

    def choose(self, feats: dict) -> str:
        """The rung to try first."""
        s = self.scores(feats)
        return max(self.rungs, key=lambda t: (s[t], -self.rungs.index(t)))

    def update(self, feats: dict, rung: str, correct: bool, cost_usd: float) -> float:
        """Learn from one outcome; returns the reward."""
        x, r = self.x(feats), self.reward(correct, cost_usd)
        self.A[rung] += np.outer(x, x)
        self.b[rung] += r * x
        self.n[rung] += 1
        return r

    def chooser(self, nr: Any) -> Callable[[str, Any], str]:
        """A ``pipeline.NeuroRoute.tier_chooser`` for ``nr``: (query, estimate) -> rung."""
        from eval.tier_outcomes import features, rule_rung

        return lambda query, est: self.choose(features(est, query, rule_rung(nr, query, est)))

    # ------------------------------------------------------------ persist
    def to_dict(self) -> dict:
        """JSON-ready state."""
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_") and k != "cost_ref"}
        d["A"] = {t: a.tolist() for t, a in self.A.items()}
        d["b"] = {t: v.tolist() for t, v in self.b.items()}
        return d

    def save(self, path: Path = STATE_FILE) -> Path:
        """Write the state as JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path = STATE_FILE) -> Optional["BanditRouter"]:
        """The saved state, or None."""
        p = Path(path)
        return cls(**json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


def default_bandit(feature_names: list, cost: dict, **kw: Any) -> BanditRouter:
    """A fresh bandit (no pulls yet)."""
    return BanditRouter(list(feature_names), dict(cost), **kw)
