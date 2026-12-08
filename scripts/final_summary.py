"""One table for the five headline systems on the held-out test split, with bootstrap 95% CIs for NeuroRoute.

    python eval/run_benchmark.py --split test --systems always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute \
        --out results/benchmark/final
    python scripts/final_summary.py            # -> results/final_summary.csv, and prints the table

Columns: accuracy, average cost, average and p95 latency, escalation rate, router overhead (the risk estimator's
share of total cost and of total latency), misroute rate (moderate / high-risk queries answered wrong on the cheap
path) and human-review rate (answers held back for a person). The metrics are recomputed from per_query.csv with
eval/run_benchmark.summarize, the same code that writes summary.csv. NeuroRoute's accuracy and average cost get a
percentile bootstrap 95% CI (10,000 resamples of the 108 queries, fixed seed). ``simulated`` = True marks a mock run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.run_benchmark import summarize  # noqa: E402

SYSTEMS = ["always_small", "always_large", "fixed_rag_large", "kitchen_sink", "neuroroute"]
LABELS = {"always_small": "always-small", "always_large": "always-large", "fixed_rag_large": "fixed RAG+large",
          "kitchen_sink": "kitchen sink", "neuroroute": "NeuroRoute"}
COLUMNS = ["system", "label", "split", "n", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "avg_cost_usd",
           "avg_cost_ci_low", "avg_cost_ci_high", "avg_latency_ms", "p95_latency_ms", "escalation_rate",
           "router_overhead_cost_pct", "router_overhead_latency_pct", "misroute_rate", "human_review_rate",
           "simulated"]


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of ``values``."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def final_table(per_query: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """The final summary: one row per system in SYSTEMS order, CIs on NeuroRoute's row."""
    pq = per_query[per_query["system"].isin(SYSTEMS)]
    s = summarize(pq)                               # indexed by system
    rows = []
    for name in SYSTEMS:
        r, g = s.loc[name], pq[pq["system"] == name]
        row = {"system": name, "label": LABELS[name], "split": str(g["split"].iloc[0]), "n": int(r["n"]),
               "accuracy": r["accuracy"], "avg_cost_usd": r["avg_cost_usd"], "avg_latency_ms": r["avg_latency_ms"],
               "p95_latency_ms": r["p95_latency_ms"], "escalation_rate": r["escalation_rate"],
               "router_overhead_cost_pct": r["router_overhead_cost_pct"],
               "router_overhead_latency_pct": r["router_overhead_latency_pct"], "misroute_rate": r["misroute_rate"],
               "human_review_rate": r["needs_review"] / r["n"],
               "simulated": bool(g["simulated"].astype(str).str.lower().eq("true").any())}
        if name == "neuroroute":
            row["accuracy_ci_low"], row["accuracy_ci_high"] = bootstrap_ci(
                g["correct"].astype(float).to_numpy(), n_boot, seed)
            row["avg_cost_ci_low"], row["avg_cost_ci_high"] = bootstrap_ci(
                g["cost_usd"].astype(float).to_numpy(), n_boot, seed)
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def show(t: pd.DataFrame) -> str:
    """The table as Markdown, for the terminal."""
    def ci(lo: float, hi: float, f: str) -> str:
        return "" if pd.isna(lo) else f" [{f.format(lo)}–{f.format(hi)}]"
    head = ("| System | Accuracy | Avg cost | Avg latency | p95 latency | Escalation | Router overhead (cost / latency)"
            " | Misroute | Human review |\n|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for _, r in t.iterrows():
        lines.append(f"| {r['label']} | {r['accuracy']:.1%}{ci(r['accuracy_ci_low'], r['accuracy_ci_high'], '{:.1%}')}"
                     f" | ${r['avg_cost_usd']:.6f}{ci(r['avg_cost_ci_low'], r['avg_cost_ci_high'], '${:.6f}')}"
                     f" | {r['avg_latency_ms']:,.0f} ms | {r['p95_latency_ms']:,.0f} ms | {r['escalation_rate']:.1%}"
                     f" | {r['router_overhead_cost_pct']:.1f}% / {r['router_overhead_latency_pct']:.1f}%"
                     f" | {r['misroute_rate']:.1%} | {r['human_review_rate']:.1%} |")
    sim = t["simulated"].any()
    return ("SIMULATED (LLM_PROVIDER=mock): mock models, not real results.\n" if sim else "") + "\n".join(lines)


def main() -> None:
    """Command line: read a test-split run, write results/final_summary.csv, print the table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(ROOT / "results" / "benchmark" / "final" / "latest"))
    ap.add_argument("--out", default=str(ROOT / "results" / "final_summary.csv"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pq = pd.read_csv(Path(a.run) / "per_query.csv")
    if set(pq["split"].astype(str)) != {"test"}:
        sys.exit(f"{a.run} is not a test-split-only run: {sorted(set(pq['split']))}")
    t = final_table(pq, a.n_boot, a.seed)
    t.to_csv(a.out, index=False)
    print(show(t))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
