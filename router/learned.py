"""Learned router: picks the first rung from the estimator's features, trained on logged outcomes.

The rule-based graph builder (router/graph_builder.py) maps the estimate to a graph with hand-written rules. The
learned router replaces that one decision with a model fitted to what actually happened:

    for each rung t:   p_t(x) = P(rung t answers correctly | features x)      one logistic regression per rung
    choose             argmax_t  p_t(x) - λ · cost_t / cost_ref                 cost_t: that rung's average cost

Training data is eval/tier_outcomes.py's table on the DEV split only (every rung run once on every dev question).
λ trades accuracy for cost; ``fit`` picks it by 5-fold cross-validation on dev: the most accurate λ whose dev cost
is no higher than the rule-based router's dev cost, so the two are compared at the same budget. Sweeping λ traces
the learned router's cost / accuracy curve (the dotted line on the Pareto chart).

Two ways to use it (eval/baselines.py):
  learned_router       the chosen rung's answer is final (one shot, no escalation)
  neuroroute_learned   the chosen rung is the first attempt; NeuroRoute's confidence check, escalation, high-risk
                       rule and review exit then run as usual (pipeline.NeuroRoute.tier_chooser)

The model is saved as plain JSON numbers (data/learned_router.json): no pickle, nothing executable.
In mock mode it learns the simulator's behaviour, so its results are SIMULATED like everything else.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "data" / "learned_router.json"
LAMBDAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]


@dataclass
class LearnedRouter:
    """Per-rung logistic models over standardised features, and the λ that trades accuracy for cost."""
    rungs: list
    feature_names: list
    mean: list
    scale: list
    coef: dict                       # rung -> list of weights
    intercept: dict                  # rung -> float
    cost: dict                       # rung -> average cost per query on dev (USD)
    cost_ref: float                  # the most expensive rung's average cost: makes λ unitless
    lam: float = 0.2
    mode: str = "mock"
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ predict
    def _x(self, feats: dict) -> np.ndarray:
        x = np.array([float(feats.get(f, 0.0)) for f in self.feature_names])
        return (x - np.array(self.mean)) / np.array(self.scale)

    def p_correct(self, feats: dict) -> dict:
        """rung -> predicted probability that this rung answers correctly."""
        x = self._x(feats)
        return {t: float(1 / (1 + np.exp(-(np.dot(self.coef[t], x) + self.intercept[t])))) for t in self.rungs}

    def choose(self, feats: dict, lam: Optional[float] = None) -> str:
        """The rung with the best expected correctness minus λ × relative cost."""
        lam = self.lam if lam is None else lam
        p = self.p_correct(feats)
        return max(self.rungs, key=lambda t: (p[t] - lam * self.cost[t] / self.cost_ref, -self.rungs.index(t)))

    def chooser(self, nr: Any) -> Callable[[str, Any], str]:
        """A ``pipeline.NeuroRoute.tier_chooser`` for the NeuroRoute instance ``nr``: (query, estimate) -> rung."""
        from eval.tier_outcomes import features, rule_rung

        return lambda query, est: self.choose(features(est, query, rule_rung(nr, query, est)))

    # ------------------------------------------------------------ persist
    def to_dict(self) -> dict:
        """JSON-ready."""
        return dict(self.__dict__)

    def save(self, path: Path = MODEL_FILE) -> Path:
        """Write the model as JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> Optional["LearnedRouter"]:
        """The saved model, or None when there is none."""
        p = Path(path)
        return cls(**json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


# ----------------------------------------------------------------- training
def _wide(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(features per question, correct per question × rung, cost per question × rung)."""
    fcols = [c for c in df.columns if c.startswith("f_")]
    X = df.groupby("id")[fcols].first()
    y = df.pivot_table(index="id", columns="rung", values="correct", aggfunc="first").astype(float).loc[X.index]
    cost = df.pivot_table(index="id", columns="rung", values="cost_usd", aggfunc="first").loc[X.index]
    return X, y, cost


def _fit_models(X: pd.DataFrame, y: pd.DataFrame, rungs: list, C: float) -> tuple[list, list, dict, dict]:
    import warnings

    from sklearn.linear_model import LogisticRegression

    warnings.filterwarnings("ignore", message="Unknown solver options")      # scipy / sklearn version chatter

    mean = X.mean().values
    scale = X.std(ddof=0).replace(0, 1.0).values
    Z = (X.values - mean) / scale
    coef, icpt = {}, {}
    for t in rungs:
        yt = y[t].values
        if yt.min() == yt.max():                            # every dev question right (or wrong) on this rung
            coef[t], icpt[t] = [0.0] * Z.shape[1], float(8.0 if yt[0] else -8.0)
            continue
        m = LogisticRegression(C=C, max_iter=2000).fit(Z, yt)
        coef[t], icpt[t] = m.coef_[0].tolist(), float(m.intercept_[0])
    return mean.tolist(), scale.tolist(), coef, icpt


def evaluate(router: LearnedRouter, df: pd.DataFrame, lam: Optional[float] = None) -> dict:
    """Accuracy and cost per 1,000 queries of the one-shot learned router on the questions in ``df`` (estimator
    cost included), from the outcome table, without rerunning anything."""
    X, y, cost = _wide(df)
    router_cost = df.groupby("id")["router_cost_usd"].first().loc[X.index]
    picks = [router.choose(X.loc[i].to_dict(), lam) for i in X.index]
    acc = float(np.mean([y.loc[i, t] for i, t in zip(X.index, picks)]))
    usd = float(np.mean([cost.loc[i, t] + router_cost.loc[i] for i, t in zip(X.index, picks)]))
    return {"accuracy": acc, "cost_per_1k_usd": usd * 1000, "n": len(X),
            "picks": pd.Series(picks).value_counts().to_dict()}


def fit(outcomes: pd.DataFrame, budget_cost_per_1k: Optional[float] = None, C: float = 1.0, folds: int = 5,
        seed: int = 0, mode: str = "mock") -> LearnedRouter:
    """Fit on the DEV rows of the outcome table. λ: by ``folds``-fold cross-validation on dev, the most accurate λ
    whose cross-validated cost per 1,000 queries is within ``budget_cost_per_1k`` (the rule-based router's dev cost;
    None: the most accurate λ, ties to the cheaper)."""
    dev = outcomes[outcomes["split"] == "dev"]
    if dev.empty:
        raise ValueError("no dev rows in the outcome table: the learned router trains on the dev split only")
    rungs = [t for t in ["small", "rag_medium", "large", "multi_verify"] if t in set(dev["rung"])]
    X, y, cost = _wide(dev)
    avg_cost = {t: float(cost[t].mean()) for t in rungs}

    def make(Xtr, ytr, lam=0.2):
        mean, scale, coef, icpt = _fit_models(Xtr, ytr, rungs, C)
        return LearnedRouter(rungs, list(X.columns), mean, scale, coef, icpt, avg_cost, max(avg_cost.values()), lam,
                             mode)

    # cross-validated predictions on dev for every λ
    rng = np.random.default_rng(seed)
    ids = np.array(X.index)
    rng.shuffle(ids)
    parts = np.array_split(ids, folds)
    rcost = dev.groupby("id")["router_cost_usd"].first()
    cv = {lam: {"correct": [], "cost": []} for lam in LAMBDAS}
    for k in range(folds):
        test_ids = set(parts[k])
        tr = [i for i in X.index if i not in test_ids]
        m = make(X.loc[tr], y.loc[tr])
        for i in parts[k]:
            f = X.loc[i].to_dict()
            for lam in LAMBDAS:
                t = m.choose(f, lam)
                cv[lam]["correct"].append(y.loc[i, t])
                cv[lam]["cost"].append(cost.loc[i, t] + rcost.loc[i])
    table = [(lam, float(np.mean(v["correct"])), float(np.mean(v["cost"])) * 1000) for lam, v in cv.items()]
    ok = [r for r in table if budget_cost_per_1k is None or r[2] <= budget_cost_per_1k] or [min(table, key=lambda r: r[2])]
    lam = max(ok, key=lambda r: (r[1], -r[2]))[0]
    router = make(X, y, lam)
    router.meta = {"trained_on": "dev", "n_dev": int(len(X)), "C": C, "folds": folds,
                   "budget_cost_per_1k_usd": budget_cost_per_1k,
                   "cv": [{"lambda": l, "accuracy": round(a, 4), "cost_per_1k_usd": round(c, 4)} for l, a, c in table]}
    return router


def curve(router: LearnedRouter, outcomes: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """The learned router's cost / accuracy for every λ on one split (the dotted curve on the Pareto chart)."""
    df = outcomes[outcomes["split"] == split]
    rows = []
    for lam in LAMBDAS:
        e = evaluate(router, df, lam)
        rows.append({"lambda": lam, "accuracy": e["accuracy"], "cost_per_1k_usd": e["cost_per_1k_usd"], "n": e["n"],
                     "chosen": lam == router.lam})
    return pd.DataFrame(rows)
