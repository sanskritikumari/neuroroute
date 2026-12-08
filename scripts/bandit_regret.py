"""Regret of the contextual bandit, replayed on the outcome table: results/bandit_regret.png and .csv.

    python scripts/bandit_regret.py                 # 30 streams of 2,000 queries drawn from results/tier_outcomes.csv
    python scripts/bandit_regret.py --length 0      # each question exactly once per stream (360 here), no repeats

Every rung's outcome is known for every question (eval/tier_outcomes.py), so the best rung per question, and its
reward, are known too. Each policy sees the questions one at a time in a shuffled order, picks a rung, and receives
that rung's reward (correct − μ · cost / cost_ref). Regret after t questions = Σ (best reward − received reward).
A stream is 2,000 queries drawn with replacement from the table's questions (a production stream repeats similar
questions; 360 distinct questions are too few for a 22-feature model per rung to finish learning), or, with
``--length 0``, every question once. The summary reports both totals and the regret per query over the last
quarter of the stream: the rate a policy has settled at once it has learned.

Caveat: this scores the FIRST rung only. NeuroRoute's rule-based router deliberately starts cheap and relies on
escalation to fix a wrong first answer, so its first-rung regret overstates what its users see.

Policies:
  LinUCB, linear Thompson sampling     the contextual bandits (router/bandit.py), learning online from zero
  ε-greedy (no context)                learns one average reward per rung, explores 10% of the time
  random                               a rung uniformly at random
  rule-based router                    the rung NeuroRoute's graph builder starts at (no learning)
  learned router (offline)             router/learned.py, trained on the dev split beforehand
  best fixed rung (hindsight)          the single rung with the highest total reward on the stream

A policy that learns shows a curve that bends: its regret per question falls as it sees more questions. Flat-slope
straight lines are fixed policies, which never improve. In mock mode the outcomes are SIMULATED.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from router.learned import LearnedRouter

OUTCOMES = ROOT / "results" / "tier_outcomes.csv"
RUNGS = ["small", "rag_medium", "large", "multi_verify"]


def tables(df: pd.DataFrame, mu: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """(features per question, reward per question × rung, rule-based rung per question, mean cost per rung)."""
    fcols = [c for c in df.columns if c.startswith("f_")]
    X = df.groupby("id")[fcols].first()
    correct = df.pivot_table(index="id", columns="rung", values="correct", aggfunc="first").astype(float).loc[X.index]
    cost = df.pivot_table(index="id", columns="rung", values="cost_usd", aggfunc="first").loc[X.index]
    mean_cost = {t: float(cost[t].mean()) for t in RUNGS}
    R = correct[RUNGS] - mu * cost[RUNGS] / max(mean_cost.values())
    rule_cols = [f"f_rule_{t}" for t in RUNGS]
    rule = X[rule_cols].idxmax(axis=1).str.replace("f_rule_", "", regex=False) if set(rule_cols) <= set(X.columns) \
        else pd.Series("small", index=X.index)
    return X, R, rule, mean_cost


def replay(X: pd.DataFrame, R: pd.DataFrame, rule: pd.Series, mean_cost: dict, mu: float, order: np.ndarray,
           seed: int, learned: Optional["LearnedRouter"] = None) -> dict:
    """Cumulative regret per policy along one ordering of the questions."""
    from router.bandit import BanditRouter

    best = R.max(axis=1)
    feats = list(X.columns)
    linucb = BanditRouter(feats, mean_cost, mu=mu, alpha=0.5, algo="linucb", seed=seed)
    ts = BanditRouter(feats, mean_cost, mu=mu, algo="ts", v=0.25, seed=seed)
    rng = np.random.default_rng(seed)
    eg_sum, eg_n = dict.fromkeys(RUNGS, 0.0), dict.fromkeys(RUNGS, 0)
    best_fixed = R.loc[order].sum().idxmax()
    out = {k: [] for k in ("LinUCB", "Thompson sampling", "ε-greedy (no context)", "random", "rule-based router",
                           "learned router (offline)", "best fixed rung (hindsight)")}
    acc = dict.fromkeys(out, 0.0)
    for qid in order:
        f, r, b = X.loc[qid].to_dict(), R.loc[qid], best.loc[qid]
        picks = {}
        for name, bandit in (("LinUCB", linucb), ("Thompson sampling", ts)):
            t = bandit.choose(f)
            picks[name] = t
            bandit.A[t] += np.outer(bandit.x(f), bandit.x(f))
            bandit.b[t] += r[t] * bandit.x(f)
        t = (RUNGS[int(rng.integers(4))] if rng.random() < 0.1 or min(eg_n.values()) == 0 and rng.random() < 0.5
             else max(RUNGS, key=lambda k: eg_sum[k] / eg_n[k] if eg_n[k] else 0.0))
        eg_sum[t] += r[t]
        eg_n[t] += 1
        picks["ε-greedy (no context)"] = t
        picks["random"] = RUNGS[int(rng.integers(4))]
        picks["rule-based router"] = rule.loc[qid]
        if learned is not None:
            picks["learned router (offline)"] = learned.choose(f)
        picks["best fixed rung (hindsight)"] = best_fixed
        for name in out:
            if name in picks:
                acc[name] += b - r[picks[name]]
                out[name].append(acc[name])
    return {k: v for k, v in out.items() if v}


def run(df: pd.DataFrame, mu: float = 0.2, streams: int = 30, seed: int = 0, length: int = 2000
        ) -> tuple[pd.DataFrame, dict]:
    """Replay ``streams`` streams of ``length`` queries drawn with replacement (``length`` 0: each question once, in a
    shuffled order); returns (per-step mean / p10 / p90 regret per policy, summary)."""
    from router.learned import LearnedRouter

    X, R, rule, mean_cost = tables(df, mu)
    learned = LearnedRouter.load()
    if learned is not None and set(learned.feature_names) - set(X.columns):
        learned = None
    rng = np.random.default_rng(seed)
    ids = X.index.values
    orders = [rng.permutation(ids) if not length else rng.choice(ids, length, replace=True) for _ in range(streams)]
    runs = [replay(X, R, rule, mean_cost, mu, o, seed + k, learned) for k, o in enumerate(orders)]
    rows = []
    for name in runs[0]:
        M = np.array([r[name] for r in runs])
        for t in range(M.shape[1]):
            rows.append({"policy": name, "t": t + 1, "regret_mean": M[:, t].mean(),
                         "regret_p10": np.percentile(M[:, t], 10), "regret_p90": np.percentile(M[:, t], 90)})
    curves = pd.DataFrame(rows)
    n = int(curves["t"].max())
    final = curves[curves["t"] == n].set_index("policy")["regret_mean"]
    q3 = curves[curves["t"] == (3 * n) // 4].set_index("policy")["regret_mean"]
    summary = {"distinct_questions": int(len(X)), "stream_length": n, "with_replacement": bool(length),
               "streams": streams, "mu": mu, "final_regret": final.round(2).to_dict(),
               "regret_per_query_last_quarter": ((final - q3) / (n - (3 * n) // 4)).round(4).to_dict()}
    return curves, summary


def bandit_takeaway(summary: dict) -> str:
    """The chart's title: LinUCB's final regret against the rule-based router's (the policy it would replace)."""
    fr = summary.get("final_regret") or {}
    lin, rule = fr.get("LinUCB"), fr.get("rule-based router")
    if not lin or not rule:
        return "Contextual bandit: regret while it learns where to start"
    return (f"The LinUCB bandit learns where to start: {1 - lin / rule:.0%} less regret than the rule-based router "
            f"after {summary.get('stream_length', '')} queries")


def plot(curves: pd.DataFrame, summary: dict, out: Path, simulated: bool) -> Path:
    """Cumulative regret per policy: mean over the streams, with the 10th–90th percentile band for the bandits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from eval import plots as P

    from ui.theme import CHART

    pc = CHART["policies"]   # colours from ui/theme.py; dashes mark the fixed (non-learning) policies
    style = {
        "LinUCB": (pc["LinUCB"], "-", 2.4), "Thompson sampling": (pc["Thompson sampling"], "-", 2.0),
        "ε-greedy (no context)": (pc["ε-greedy (no context)"], "-", 1.6),
        "learned router (offline)": (pc["learned router (offline)"], (0, (1, 2)), 1.8),
        "rule-based router": (pc["rule-based router"], (0, (5, 3)), 1.6),
        "best fixed rung (hindsight)": (pc["best fixed rung (hindsight)"], (0, (5, 3)), 1.4),
        "random": (pc["random"], (0, (2, 2)), 1.4)}
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    fig.patch.set_facecolor(P.BG)
    P._style(ax, grid_axis="both")
    n = int(curves["t"].max())
    ends = []
    for name, (color, ls, lw) in style.items():
        c = curves[curves["policy"] == name]
        if c.empty:
            continue
        ax.plot(c["t"], c["regret_mean"], color=color, linestyle=ls, linewidth=lw, zorder=3)
        if name in ("LinUCB", "Thompson sampling"):
            ax.fill_between(c["t"], c["regret_p10"], c["regret_p90"], color=color, alpha=0.12, linewidth=0, zorder=2)
        ends.append((float(c["regret_mean"].iloc[-1]), name, color))
    # direct labels in a column just outside the plot, pushed apart vertically, with a leader to each line's end
    ends.sort()
    ymax = max(e[0] for e in ends)
    gap = ymax * 0.055
    placed = []
    for y, name, color in ends:
        yl = max(y, placed[-1] + gap) if placed else y
        placed.append(yl)
        ax.annotate(f"{name}  {y:.1f}", xy=(n, y), xytext=(1.03, yl), textcoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=P.FONT["note"], color=P.INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=0.9, shrinkA=2, shrinkB=0, relpos=(0, 0.5)))
    ax.set_xlim(0, n)
    ax.set_ylim(0, max(placed) * 1.04)
    ax.set_xlabel("queries seen", color=P.MUTED, fontsize=P.FONT["label"])
    ax.set_ylabel("cumulative regret vs the best rung per question", color=P.MUTED, fontsize=P.FONT["label"])
    P._SIMULATED = simulated
    P._titles(fig, ax, bandit_takeaway(summary),
              f"mean of {summary['streams']} streams of {n} queries"
              + (f" drawn from {summary['distinct_questions']} questions" if summary.get("with_replacement") else "")
              + " · reward = correct − "
              f"{summary['mu']:g} × relative cost · bands: 10th–90th percentile · dashed = fixed policies")
    return P._save(fig, out)


def main(argv: Optional[list] = None) -> int:
    """Command line: replay, write results/bandit_regret.csv and .png, print the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", default=str(OUTCOMES))
    ap.add_argument("--mu", type=float, default=0.2, help="cost weight in the reward")
    ap.add_argument("--streams", type=int, default=30)
    ap.add_argument("--length", type=int, default=2000, help="queries per stream, drawn with replacement (0: each once)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    df = pd.read_csv(a.outcomes)
    simulated = bool(df.get("simulated", pd.Series([False])).astype(str).str.lower().isin(("true", "1")).any())
    curves, summary = run(df, a.mu, a.streams, length=a.length)
    out = Path(a.out)
    curves.to_csv(out / "bandit_regret.csv", index=False)
    import json

    summary["simulated"] = simulated
    (out / "bandit_regret.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    p = plot(curves, summary, out / "bandit_regret.png", simulated)
    print(json.dumps(summary, indent=1))
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
