"""Train the learned router on the DEV split and trace its cost / accuracy curve on TEST.

    python scripts/train_learned_router.py --mock        # -> data/learned_router.json, results/learned_router_curve.csv

1. results/tier_outcomes.csv: every rung run once on every question (eval/tier_outcomes.py; reused if present
   and from the same mode, unless --refresh).
2. The rule-based router's DEV cost per 1,000 queries (a fresh dev-split NeuroRoute run): the learned router's λ is
   chosen by cross-validation on dev as the most accurate one that costs no more than that.
3. Fit one logistic model per rung on dev, save data/learned_router.json (plain JSON).
4. The curve: one-shot accuracy and cost for every λ on TEST, from the outcome table -> results/learned_router_curve.csv
   (the dotted line on the Pareto chart).

Then benchmark both learned systems against the rule-based one:
    python eval/run_benchmark.py --split test --systems always_large,kitchen_sink,neuroroute,learned_router,neuroroute_learned
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config, load_config  # noqa: E402

CURVE = ROOT / "results" / "learned_router_curve.csv"


def rule_based_dev_cost(cfg: "Config") -> float:
    """NeuroRoute's (rule-based) cost per 1,000 queries on the dev split, from a fresh run."""
    from eval.run_benchmark import load_dataset, run_benchmark, summarize

    df = run_benchmark(cfg, load_dataset(split="dev"), ["neuroroute"], workers=4,
                       cache=None, components=None)
    return float(summarize(df).loc["neuroroute", "cost_per_1k_usd"])


def main(argv: Optional[list] = None) -> int:
    """Command line: outcomes → fit on dev → save → test curve."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="rerun every rung even if results/tier_outcomes.csv exists")
    ap.add_argument("--C", type=float, default=1.0, help="logistic regression regularisation (smaller = stronger)")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from eval.tier_outcomes import OUT, tier_outcomes
    from eval.run_benchmark import load_dataset
    from router.learned import MODEL_FILE, curve, evaluate, fit

    cfg = load_config("mock" if a.mock else None)
    cfg.semantic_cache.enabled = False
    sim = cfg.mode == "mock"
    o = pd.read_csv(OUT) if OUT.exists() and not a.refresh else None
    if o is None or bool(o["simulated"].iloc[0]) != sim:
        print("running every rung on every question …")
        o = tier_outcomes(cfg, load_dataset())
        o["simulated"] = sim
        o.to_csv(OUT, index=False)
    budget = rule_based_dev_cost(cfg)
    router = fit(o, budget_cost_per_1k=budget, C=a.C, mode=cfg.mode)
    router.save(MODEL_FILE)
    c = curve(router, o, "test")
    c["simulated"] = sim
    c.to_csv(CURVE, index=False)
    e = evaluate(router, o[o["split"] == "test"])
    tag = "  (SIMULATED)" if sim else ""
    print(f"trained on {router.meta['n_dev']} dev questions; λ = {router.lam} (rule-based dev cost ${budget:.3f} / 1k)"
          f"{tag}\nsaved {MODEL_FILE}\none-shot on TEST: accuracy {e['accuracy']:.1%}, ${e['cost_per_1k_usd']:.3f} / 1k,"
          f" rungs {e['picks']}\ncurve -> {CURVE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
