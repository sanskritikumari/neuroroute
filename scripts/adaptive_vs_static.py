"""Static vs online-adaptive thresholds on the held-out test stream.

    python scripts/adaptive_vs_static.py                # live if keys are set, else SIMULATED
    python scripts/adaptive_vs_static.py --seeds 5 --window 20

Static     NeuroRoute with its thresholds frozen (defaults + data/tuned.json from the dev split).
Adaptive   the same starting thresholds, with router/optimizer.py learning online: queries arrive in shuffled
           order, each is answered first, then its label (correct or not) is fed back, and the optimizer updates
           the thresholds every ``optimizer.every_n`` labelled queries. Each answer is scored before its own label
           is seen (prequential), so the adaptive run never peeks.

Both runs see the same test questions in the same order (``--seeds`` shuffles; static doesn't depend on order).
Correctness is scored with eval/scoring.score_item, as in the benchmark.

Cost at equal accuracy: the two runs usually end at different accuracies, so static's cost-vs-accuracy curve is
traced by shifting all its thresholds by -0.30..+0.08, and static's cost is read off that curve at adaptive's
accuracy (the cheapest static setting reaching it, and a linear interpolation between neighbouring settings).
That sweep is evaluated on the test stream itself, so it is an "oracle" static: the best fixed setting in
hindsight, a deliberately strong baseline.

Outputs: results/adaptive_vs_static.png (cumulative cost, rolling accuracy, thresholds over time, cost vs
accuracy), results/adaptive_vs_static.csv (every query of every run) and results/adaptive_vs_static.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import ROOT, Config, load_config, sim_tag  # noqa: E402

TIERS = ("low", "medium", "high")
Scorer = Callable[[dict, str], bool]          # (dataset item, answer) -> correct
SHIFTS = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.08]


def frozen(cfg: Config) -> Config:
    """A copy of the config with online learning and learned-threshold loading switched off."""
    c = copy.deepcopy(cfg)
    c.optimizer = replace(c.optimizer, enabled=False, load_learned=False)
    c.semantic_cache = replace(c.semantic_cache, enabled=False)
    return c


def run_static(cfg: Config, comps: dict, items: list[dict], score: Scorer) -> dict:
    """Run NeuroRoute with frozen thresholds on every item; returns {id: correct, cost, latency, ...}."""
    from pipeline import NeuroRoute

    nr = NeuroRoute(frozen(cfg), comps)
    out = {}
    for it in items:
        r = nr.run(it["query"], log=False)
        out[it["id"]] = {"correct": score(it, r.answer), "cost": r.total_cost_usd, "latency": r.total_latency_ms,
                         "escalated": r.escalated, "risk": r.risk_tier}
    return out


def run_adaptive(cfg: Config, comps: dict, items: list[dict], score: Scorer, workdir: Path) -> list[dict]:
    """Run the stream with online threshold learning (answer first, then feed the label back); one row per query."""
    from logger import RunLogger
    from pipeline import NeuroRoute

    c = copy.deepcopy(cfg)
    c.optimizer = replace(c.optimizer, enabled=True, load_learned=False, thresholds_file=workdir / "thresholds.json",
                          history_file=workdir / "history.jsonl")
    c.log_path = workdir / "runs.jsonl"
    nr = NeuroRoute(c, comps, logger=RunLogger(c.log_path))
    rows = []
    for i, it in enumerate(items):
        before = dict(nr.cfg.thresholds.accept)
        alts = [x.strip() for x in it["expected_answer"].split("|")]
        n_upd = nr.optimizer.state.get("updates", 0)
        # answer first, then the label is fed back: run(gold=...) logs the run, scores every step against the gold
        # answer (the optimizer learns from the first step's (confidence, correct)), and lets the optimizer update.
        # The answer is computed before the label is used, so nothing leaks into the prediction.
        r = nr.run(it["query"], log=True, gold=alts[0], aliases=alts[1:], answer_type=it["answer_type"])
        ok = score(it, r.answer)
        upd = nr.optimizer.state.get("updates", 0) > n_upd
        rows.append({"i": i, "id": it["id"], "correct": ok, "cost": r.total_cost_usd, "latency": r.total_latency_ms,
                     "escalated": r.escalated, "risk": r.risk_tier, "updated": bool(upd),
                     **{f"th_{t}": before[t] for t in TIERS}})
    return rows


def static_curve(cfg: Config, comps: dict, items: list[dict], score: Scorer,
                 shifts: Sequence[float] = SHIFTS) -> pd.DataFrame:
    """Static accuracy and cost with all thresholds shifted by each value in ``shifts``."""
    pts = []
    for d in shifts:
        c = copy.deepcopy(cfg)
        for t in TIERS:
            lo, hi = c.optimizer.bounds[t]
            c.thresholds.accept[t] = float(min(hi, max(lo, c.thresholds.accept[t] + d)))
        res = run_static(c, comps, items, score)
        pts.append({"shift": d, "accuracy": np.mean([v["correct"] for v in res.values()]),
                    "avg_cost": np.mean([v["cost"] for v in res.values()]),
                    "avg_latency": np.mean([v["latency"] for v in res.values()]),
                    **{f"th_{t}": c.thresholds.accept[t] for t in TIERS}})
    return pd.DataFrame(pts).sort_values("accuracy")


def cost_at_accuracy(curve: pd.DataFrame, acc: float) -> dict:
    """Static's cost to reach ``acc``: the cheapest setting at or above it, and a linear interpolation on the
    lower envelope (cheapest cost for each accuracy level, made monotone)."""
    reach = curve[curve["accuracy"] >= acc - 1e-12]
    cheapest = float(reach["avg_cost"].min()) if len(reach) else float("nan")
    env = curve.groupby("accuracy")["avg_cost"].min().sort_index()
    env = env[::-1].cummin()[::-1]                               # never cheaper to be more accurate
    xs, ys = env.index.to_numpy(), env.to_numpy()
    interp = float(np.interp(acc, xs, ys)) if xs.min() <= acc <= xs.max() else float("nan")
    return {"cheapest_reaching": cheapest, "interpolated": interp, "in_range": bool(xs.min() <= acc <= xs.max())}


def plot(static_rows: pd.DataFrame, adaptive: pd.DataFrame, curve: pd.DataFrame, start: dict, window: int,
         out: Path, simulated: bool, title_note: str, equal: Optional[dict] = None) -> Path:
    """Draw the 4-panel comparison (cumulative cost, rolling accuracy, thresholds, cost vs accuracy)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    import eval.plots as P

    P._SIMULATED = simulated
    STATIC, ADAPT = P.CHART["recessive"], P.SYSTEM_STYLE["neuroroute"]["color"]   # static: dashed, recessive
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.patch.set_facecolor(P.BG)
    (a1, a3), (a2, a4) = axes
    for a in axes.ravel():
        P._style(a)
    n = adaptive["i"].max() + 1
    x = np.arange(1, n + 1)

    def band(ax, frame, col, color, label, cum=False, roll=False, dy=0):
        piv = frame.pivot(index="i", columns="seed", values=col).sort_index()
        if cum:
            piv = piv.cumsum()
        if roll:
            piv = piv.rolling(window, min_periods=window).mean()
        m = piv.mean(axis=1)
        ax.fill_between(x, piv.min(axis=1), piv.max(axis=1), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2.2, linestyle=(0, (5, 3)) if color == STATIC else "-")
        last = m.dropna()
        ax.annotate(label, (last.index[-1] + 1, last.iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    va="center", fontsize=P.FONT["label"], color=P.INK, fontweight="bold")
        return m

    # 1. cumulative cost
    up = static_rows.groupby("seed")["cost"].sum().mean() >= adaptive.groupby("seed")["cost"].sum().mean()
    band(a1, static_rows, "cost", STATIC, "static", cum=True, dy=7 if up else -7)
    band(a1, adaptive, "cost", ADAPT, "adaptive", cum=True, dy=-7 if up else 7)
    a1.set_title("Cumulative cost", loc="left", fontsize=P.FONT["title"], color=P.INK, fontweight="bold")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.3f}"))
    a1.set_ylabel("USD spent so far", color=P.MUTED, fontsize=P.FONT["label"])
    # 2. rolling accuracy
    hi = static_rows["correct"].mean() >= adaptive["correct"].mean()
    band(a2, static_rows, "correct", STATIC, "static", roll=True, dy=7 if hi else -7)
    band(a2, adaptive, "correct", ADAPT, "adaptive", roll=True, dy=-7 if hi else 7)
    a2.set_title(f"Rolling accuracy (last {window} queries)", loc="left", fontsize=P.FONT["title"], color=P.INK, fontweight="bold")
    a2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a2.set_xlabel("query in the stream (shuffled test split)", color=P.MUTED, fontsize=P.FONT["label"])
    # 3. thresholds over time
    ends = {}
    for t in TIERS:
        col = P.TIER_COLORS[t]
        piv = adaptive.pivot(index="i", columns="seed", values=f"th_{t}").sort_index()
        a3.fill_between(x, piv.min(axis=1), piv.max(axis=1), color=col, alpha=0.12, linewidth=0, step="post")
        a3.step(x, piv.mean(axis=1), where="post", color=col, linewidth=2)
        P.state_marker(a3, n, float(piv.mean(axis=1).iloc[-1]), t, size=9)   # the tier's icon at the line's end
        a3.axhline(start[t], color=col, linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
        ends[t] = float(piv.mean(axis=1).iloc[-1])
    lo_y, hi_y = min(min(ends.values()), min(start.values())), max(max(ends.values()), max(start.values()))
    gap = max(0.012, (hi_y - lo_y) * 0.09)
    placed: list = []
    for t in sorted(TIERS, key=lambda k: ends[k]):         # nudge labels apart so none overlap
        y = ends[t]
        while any(abs(y - p) < gap for p in placed):
            y += gap / 2
        placed.append(y)
        a3.annotate(f"{t} risk {start[t]:.2f} → {ends[t]:.2f}", (n, ends[t]), xytext=(n + 2, y),
                    textcoords="data", va="center", fontsize=P.FONT["label"], color=P.INK, fontweight="bold",
                    annotation_clip=False)
    a3.set_title("Acceptance thresholds over time (adaptive)", loc="left", fontsize=P.FONT["title"], color=P.INK, fontweight="bold",
                 pad=P.SPACE["panel_pad"])
    a3.text(0, 1.01, "solid = adaptive (mean over shuffles, band = range) · dashed = static", transform=a3.transAxes,
            fontsize=P.FONT["note"], color=P.MUTED, va="bottom")
    a3.set_ylabel("threshold", color=P.MUTED, fontsize=P.FONT["label"])
    # 4. cost vs accuracy: static sweep + adaptive runs, and the comparison at equal accuracy
    cv = curve.sort_values("accuracy")
    a4.plot(cv["accuracy"], cv["avg_cost"] * 1000, color=STATIC, linewidth=1.5, linestyle=(0, (5, 3)), marker="o", markersize=4, zorder=2)
    s0 = curve.loc[curve["shift"].abs().idxmin()]
    a4.annotate(f"static, tuned\n{s0['accuracy']:.1%} · \\${s0['avg_cost'] * 1000:.3f}",
                (s0["accuracy"], s0["avg_cost"] * 1000), xytext=(-10, 0), textcoords="offset points", ha="right",
                va="center", fontsize=P.FONT["annotation"], color=P.INK)
    per = adaptive.groupby("seed").agg(acc=("correct", "mean"), cost=("cost", "mean"))
    ax_, ay_ = per["acc"].mean(), per["cost"].mean() * 1000
    a4.scatter(per["acc"], per["cost"] * 1000, color=ADAPT, s=30, zorder=3, edgecolor=P.BG, alpha=0.6)
    a4.scatter([ax_], [ay_], color=ADAPT, marker="*", s=300, zorder=5, edgecolor=P.BG)
    if equal and equal.get("in_range"):
        sy = equal["static_interpolated_per_1k"]
        d = ay_ - sy
        a4.axvline(ax_, color=P.MUTED, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
        a4.scatter([ax_], [sy], s=70, facecolor=P.BG, edgecolor=STATIC, linewidth=2, zorder=4)
        a4.annotate("", (ax_, ay_), (ax_, sy), arrowprops={"arrowstyle": "<->", "color": P.INK, "lw": 1.2,
                                                           "shrinkA": 6, "shrinkB": 8})
        word = "more" if d > 0 else "less"
        a4.annotate(f"at equal accuracy ({ax_:.1%}):\nadaptive \\${ay_:.3f} vs static \\${sy:.3f}\n"
                    f"= \\${abs(d):.3f} per 1k {word} ({abs(d) / sy:.1%})",
                    (ax_, (ay_ + sy) / 2), xytext=(14, 0), textcoords="offset points", va="center", fontsize=P.FONT["label"],
                    color=P.INK, fontweight="bold")
        a4.annotate("adaptive ★", (ax_, ay_), xytext=(-12, 10), textcoords="offset points", ha="right", fontsize=P.FONT["annotation"],
                    color=P.INK, fontweight="bold")
        a4.annotate("static at the same accuracy\n(interpolated)", (ax_, sy), xytext=(-12, -14),
                    textcoords="offset points", ha="right", va="top", fontsize=P.FONT["note"], color=P.MUTED)
    a4.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    from matplotlib.ticker import MaxNLocator

    a4.xaxis.set_major_locator(MaxNLocator(5))
    a4.set_title("Cost at equal accuracy", loc="left", fontsize=P.FONT["title"], color=P.INK, fontweight="bold", pad=P.SPACE["panel_pad"])
    a4.text(0, 1.01, "dashed line = static with every threshold shifted −0.30 … +0.08 (best fixed setting in hindsight)",
            transform=a4.transAxes, fontsize=P.FONT["note"], color=P.MUTED, va="bottom")
    a4.set_xlabel("accuracy", color=P.MUTED, fontsize=P.FONT["label"])
    a4.set_ylabel("USD per 1,000 queries", color=P.MUTED, fontsize=P.FONT["label"])
    for a in (a1, a2):
        a.set_xlim(1, n * 1.12)
    a3.set_xlim(1, n)
    a3.set_xlabel("query in the stream", color=P.MUTED, fontsize=P.FONT["label"])
    head = "Static vs online-adaptive thresholds"
    if equal and equal.get("in_range"):
        d = equal["adaptive_per_1k"] - equal["static_interpolated_per_1k"]
        head = (f"Adaptive thresholds cost \\${abs(d):.3f} per 1k {'more' if d > 0 else 'less'} than static "
                f"at equal accuracy")
    fig.suptitle(head, x=0.01, ha="left", fontsize=P.FONT["headline"], color=P.INK, fontweight="bold", y=1.0)
    fig.text(0.01, 0.955, title_note, fontsize=P.FONT["label"], color=P.MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return P._save(fig, out)


def main(argv: Optional[list] = None) -> int:
    """Command line: run both, draw the chart, write the CSV / JSON and print the equal-accuracy comparison."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--split", default="test", choices=("test", "dev", "all"))
    ap.add_argument("--seeds", type=int, default=5, help="number of shuffled stream orders")
    ap.add_argument("--window", type=int, default=20, help="rolling-accuracy window")
    ap.add_argument("--out", default=str(ROOT / "results" / "adaptive_vs_static.png"))
    a = ap.parse_args(argv)

    from components import build_components
    from eval.run_benchmark import load_dataset
    from eval.scoring import score_item

    cfg = load_config("mock" if a.mock else None)
    cfg.semantic_cache.enabled = False             # measure routing, not cache hits
    comps = build_components(cfg)
    items = load_dataset(split=a.split)
    judged: dict = {}

    def score(it, ans) -> bool:                      # same scoring as the benchmark, memoised
        k = (it["id"], ans)
        if k not in judged:
            judged[k] = bool(score_item(it, ans, judge=True, cfg=cfg).correct)
        return judged[k]

    start = dict(cfg.thresholds.accept)
    print(f"{a.split} stream: {len(items)} queries × {a.seeds} shuffles{sim_tag(cfg.mode)} · start thresholds {start} · "
          f"optimizer updates every {cfg.optimizer.every_n} labels (step ≤ {cfg.optimizer.max_step})")
    static = run_static(cfg, comps, items, score)
    s_rows, a_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(a.seeds):
            order = items[:]
            random.Random(seed).shuffle(order)
            for i, it in enumerate(order):
                s_rows.append({"seed": seed, "i": i, "id": it["id"], **static[it["id"]]})
            wd = Path(tmp) / f"seed{seed}"
            wd.mkdir()
            for r in run_adaptive(cfg, comps, order, score, wd):
                a_rows.append({"seed": seed, **r})
    S, A = pd.DataFrame(s_rows), pd.DataFrame(a_rows)
    curve = static_curve(cfg, comps, items, score)

    acc_s, cost_s = S.groupby("seed")["correct"].mean().mean(), S.groupby("seed")["cost"].mean().mean()
    per = A.groupby("seed").agg(acc=("correct", "mean"), cost=("cost", "mean"), lat=("latency", "mean"),
                                esc=("escalated", "mean"))
    acc_a, cost_a = per["acc"].mean(), per["cost"].mean()
    iso = cost_at_accuracy(curve, acc_a)
    final = {t: float(A[A["i"] == A["i"].max()][f"th_{t}"].mean()) for t in TIERS}
    summary = {
        "split": a.split, "n_queries": len(items), "seeds": a.seeds, "mode": cfg.mode, "simulated": cfg.mode == "mock",
        "start_thresholds": start, "final_thresholds_mean": final,
        "static": {"accuracy": acc_s, "cost_per_1k": cost_s * 1000, "avg_latency_ms": float(S["latency"].mean()),
                   "escalation_rate": float(S["escalated"].mean())},
        "adaptive": {"accuracy": acc_a, "accuracy_range": [per["acc"].min(), per["acc"].max()],
                     "cost_per_1k": cost_a * 1000, "cost_per_1k_range": [per["cost"].min() * 1000, per["cost"].max() * 1000],
                     "avg_latency_ms": per["lat"].mean(), "escalation_rate": per["esc"].mean(),
                     "updates_per_run": float(A.groupby("seed")["updated"].sum().mean())},
        "equal_accuracy": {"accuracy": acc_a, "static_cheapest_reaching_per_1k": iso["cheapest_reaching"] * 1000,
                           "static_interpolated_per_1k": iso["interpolated"] * 1000, "in_range": iso["in_range"],
                           "adaptive_per_1k": cost_a * 1000},
        "static_curve": curve.to_dict("records"),
    }
    note = (f"{len(items)} {a.split} queries, {a.seeds} shuffled orders · both start at "
            + ", ".join(f"{t} {v:.2f}" for t, v in start.items()) + " · adaptive: labels fed back after each query, "
            f"update every {cfg.optimizer.every_n}" + (" · SIMULATED" if cfg.mode == "mock" else ""))
    png = plot(S, A, curve, start, a.window, Path(a.out), cfg.mode == "mock", note, summary["equal_accuracy"])
    pd.concat([S.assign(mode="static"), A.assign(mode="adaptive")]).to_csv(Path(a.out).with_suffix(".csv"), index=False)
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    e = summary["equal_accuracy"]
    print(f"static   accuracy {acc_s:.1%} · ${cost_s * 1000:.3f} per 1k · escalation {summary['static']['escalation_rate']:.0%}")
    print(f"adaptive accuracy {acc_a:.1%} (range {per['acc'].min():.1%}–{per['acc'].max():.1%}) · ${cost_a * 1000:.3f} "
          f"per 1k · escalation {summary['adaptive']['escalation_rate']:.0%} · thresholds "
          + ", ".join(f"{t} {start[t]:.2f}→{final[t]:.2f}" for t in TIERS))
    if e["in_range"]:
        d = e["static_interpolated_per_1k"] - e["adaptive_per_1k"]
        print(f"at {acc_a:.1%} accuracy static costs ${e['static_interpolated_per_1k']:.3f} per 1k (interpolated; "
              f"cheapest setting reaching it ${e['static_cheapest_reaching_per_1k']:.3f}) vs adaptive "
              f"${e['adaptive_per_1k']:.3f}: adaptive is {'cheaper' if d > 0 else 'more expensive'} by "
              f"${abs(d):.3f} per 1k ({abs(d) / e['static_interpolated_per_1k']:.0%})")
    else:
        print(f"adaptive's accuracy {acc_a:.1%} is outside static's reachable range "
              f"({curve['accuracy'].min():.1%}–{curve['accuracy'].max():.1%}): no equal-accuracy comparison")
    print("saved", png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
