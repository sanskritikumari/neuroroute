"""Tune NeuroRoute's thresholds and routing gates on the DEV split only, and save them to data/tuned.json.

    python scripts/tune.py                 # live if keys are set (calls are cached: re-tuning reuses them)
    python scripts/tune.py --mock          # offline, SIMULATED
    python scripts/tune.py --cost-target 0.5 --passes 2

What is tuned (config.TUNABLE): the acceptance threshold per risk tier (accept.low / medium / high), the estimator's
flag threshold (when retrieval / calculator / vision are planned), large_model_difficulty, rag_large_difficulty and
escalation.rag_min_p. Search: coordinate descent from the current defaults, one parameter at a time over a small
grid, ``--passes`` times. Every candidate is scored by running NeuroRoute on the dev questions (eval/splits.py,
72 of 180) through the benchmark machinery, so repeated configurations are free.

Objective = the project target: maximise dev accuracy while average cost stays within ``--cost-target`` (default
50%) of always-large's average cost on dev; going over is penalised (``--penalty`` accuracy points per unit of
cost ratio). Ties go to the cheaper configuration.

The test split is never read here. Report results with `python eval/run_benchmark.py` (defaults to --split test),
which picks up data/tuned.json automatically.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT, TUNABLE, Config, get_param, load_config, set_param, sim_tag  # noqa: E402
from eval.cache import ResultCache  # noqa: E402

GRID = {
    "accept.low": [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
    "accept.medium": [0.70, 0.74, 0.78, 0.82, 0.86, 0.90],
    "accept.high": [0.80, 0.84, 0.88, 0.92, 0.95],
    "estimator.flag_threshold": [0.30, 0.40, 0.50, 0.60],
    "large_model_difficulty": [0.45, 0.55, 0.65, 0.75],
    "graph.rag_large_difficulty": [0.30, 0.40, 0.50, 0.60],
    "escalation.rag_min_p": [0.05, 0.15, 0.30],
}


def evaluate(cfg: Config, items: list[dict], comps: dict, cache: ResultCache) -> dict:
    """Run NeuroRoute with this config on the items: accuracy, cost, latency and escalation rate."""
    from eval.run_benchmark import run_benchmark

    df = run_benchmark(cfg, items, ["neuroroute"], workers=4, cache=cache, components=comps)
    return {"accuracy": float(df["correct"].mean()), "avg_cost_usd": float(df["cost_usd"].mean()),
            "avg_latency_ms": float(df["latency_ms"].mean()), "escalation_rate": float(df["escalated"].mean())}


def score(m: dict, large: dict, target: float, penalty: float) -> float:
    """Objective: accuracy, minus a penalty for average cost above the target share of always-large's."""
    ratio = m["avg_cost_usd"] / large["avg_cost_usd"] if large["avg_cost_usd"] else 0.0
    return m["accuracy"] - penalty * max(0.0, ratio - target)


def tune(cfg: Config, items: list[dict], comps: dict, cache: ResultCache, passes: int = 2, target: float = 0.5,
         penalty: float = 1.0, grid: Optional[dict] = None, log: Callable[..., None] = print) -> dict:
    """Coordinate descent over the grid on the given (dev) items; returns the best parameters and the search trace."""
    from eval.run_benchmark import run_benchmark

    grid = grid or GRID
    ldf = run_benchmark(cfg, items, ["always_large"], workers=4, cache=cache, components=comps)
    large = {"accuracy": float(ldf["correct"].mean()), "avg_cost_usd": float(ldf["cost_usd"].mean())}
    log(f"dev: {len(items)} questions · always-large accuracy {large['accuracy']:.1%}, "
        f"${large['avg_cost_usd'] * 1000:.3f} per 1k · cost target ≤ {target:.0%} of that")
    best_cfg = copy.deepcopy(cfg)
    best = evaluate(best_cfg, items, comps, cache)
    best_s = score(best, large, target, penalty)
    start = {k: get_param(cfg, k) for k in grid}
    log(f"start {start}\n  → acc {best['accuracy']:.1%}, cost {best['avg_cost_usd'] / large['avg_cost_usd']:.0%} of large, "
        f"score {best_s:.4f}")
    trace = [{"params": start, **best, "score": best_s}]
    for p in range(passes):
        changed = False
        for name, values in grid.items():
            for v in values:
                if abs(v - get_param(best_cfg, name)) < 1e-9:
                    continue
                c = copy.deepcopy(best_cfg)
                set_param(c, name, v)
                m = evaluate(c, items, comps, cache)
                sc = score(m, large, target, penalty)
                trace.append({"params": {k: get_param(c, k) for k in grid}, **m, "score": sc})
                if sc > best_s + 1e-9 or (abs(sc - best_s) <= 1e-9 and m["avg_cost_usd"] < best["avg_cost_usd"] - 1e-12):
                    best_cfg, best, best_s, changed = c, m, sc, True
                    log(f"  pass {p + 1}: {name} = {v:.2f} → acc {m['accuracy']:.1%}, cost "
                        f"{m['avg_cost_usd'] / large['avg_cost_usd']:.0%} of large, score {sc:.4f}")
        if not changed:
            break
    params = {k: get_param(best_cfg, k) for k in grid}
    return {"params": params, "start": start, "dev_metrics": best, "dev_always_large": large, "score": best_s,
            "evaluations": len(trace), "trace": trace}


def main(argv: Optional[list] = None) -> int:
    """Command line: tune on the dev split and write data/tuned.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--cost-target", type=float, default=0.5, help="max avg cost as a share of always-large's")
    ap.add_argument("--penalty", type=float, default=1.0, help="accuracy points lost per unit of cost ratio over target")
    ap.add_argument("--out", default=str(ROOT / "data" / "tuned.json"))
    a = ap.parse_args(argv)

    from components import build_components
    from eval.cache import ResultCache
    from eval.run_benchmark import load_dataset

    cfg = load_config("mock" if a.mock else None, apply_tuning=False)     # always start from the defaults
    items = load_dataset(split="dev")
    print(f"tuning on the DEV split only{sim_tag(cfg.mode)} · mode {cfg.mode}")
    t0 = time.time()
    res = tune(cfg, items, build_components(cfg), ResultCache(ROOT / "results" / "cache"), a.passes, a.cost_target,
               a.penalty)
    out = {"split": "dev", "n_dev": len(items), "mode": cfg.mode, "simulated": cfg.mode == "mock",
           "created": time.strftime("%Y-%m-%d %H:%M"), "objective": {"cost_target": a.cost_target, "penalty": a.penalty},
           **{k: v for k, v in res.items() if k != "trace"}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    (Path(a.out).with_suffix(".trace.jsonl")).write_text("\n".join(json.dumps(t) for t in res["trace"]), encoding="utf-8")
    m, L = res["dev_metrics"], res["dev_always_large"]
    print(f"\n{res['evaluations']} configurations in {time.time() - t0:.0f}s · dev accuracy {m['accuracy']:.1%} "
          f"(always-large {L['accuracy']:.1%}), cost {m['avg_cost_usd'] / L['avg_cost_usd']:.0%} of always-large")
    for k in TUNABLE:
        if k in res["params"]:
            s, e = res["start"][k], res["params"][k]
            print(f"  {k:<28} {s:.2f} → {e:.2f}" + ("" if abs(s - e) > 1e-9 else "  (unchanged)"))
    print(f"saved {a.out}; load_config() applies it. Report on test: python eval/run_benchmark.py --split test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
