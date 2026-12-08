"""Evaluate the estimator on the 15 test queries (and optionally the labelled dataset).

    python scripts/eval_estimator.py                 # live small-LLM call if keys are set, else mock
    python scripts/eval_estimator.py --llm never     # heuristics only (free)
    python scripts/eval_estimator.py --dataset       # + agreement with eval/synthetic_dataset.json labels (test split)

Prints, per query: difficulty, risk, category, flags, PASS/FAIL against the
expected outputs, and the estimator's own latency and cost.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import sim_tag, ROOT, load_config  # noqa: E402
from router.estimator import ComplexityEstimator  # noqa: E402
from tests.test_estimator import CASES, check  # noqa: E402
from router.estimator import Estimate  # noqa: E402


def flags(e: Estimate) -> str:
    """Compact needs_* flags: R(etrieval) T(ool) V(ision), '·' when off."""
    return "".join(c if v else "·" for c, v in (("R", e.needs_retrieval), ("T", e.needs_tool), ("V", e.needs_vision)))


def main() -> None:
    """Command line: run the estimator on the 15 labelled cases (or the dataset) and report agreement."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--llm", choices=["always", "when_uncertain", "never"], default=None)
    ap.add_argument("--dataset", action="store_true", help="also score agreement with eval/synthetic_dataset.json (test split)")
    args = ap.parse_args()
    cfg = load_config("mock" if args.mock else None)
    est = ComplexityEstimator(cfg, call_llm=args.llm)
    print(f"mode={cfg.mode}{sim_tag(cfg.mode)}  llm={est.call_llm}  estimator model={cfg.estimator.provider}:{cfg.estimator.model}\n")
    print(f"{'case':<24}{'diff':>6}{'risk':>6}  {'category':<10}{'flags':<7}{'ms':>8}{'$':>11}  result")
    passed, lat, cost = 0, [], 0.0
    for c in CASES:
        e = est.estimate(c["query"], c["has_image"])
        bad = check(e.to_dict(), c["expected"])
        passed += not bad
        lat.append(e.latency_ms)
        cost += e.cost_usd
        print(f"{c['id']:<24}{e.difficulty:>6.2f}{e.risk:>6.2f}  {e.risk_category:<10}{flags(e):<7}"
              f"{e.latency_ms:>8.1f}{e.cost_usd:>11.7f}  {'PASS' if not bad else 'FAIL: ' + '; '.join(bad)}")
    print(f"\n{passed}/{len(CASES)} cases pass · median latency {statistics.median(lat):.1f} ms · "
          f"total cost ${cost:.6f} (${cost / len(CASES) * 1000:.4f} per 1k queries)")

    if args.dataset:
        items = [i for i in json.loads((ROOT / "eval" / "synthetic_dataset.json").read_text()) if i["split"] == "test"]
        res = [(i, est.estimate(i["question"])) for i in items]
        acc = lambda k, f: sum(f(e) == i[k] for i, e in res) / len(res)  # noqa: E731
        hi = [(i, e) for i, e in res if i["risk"] == "high"]
        print(f"\ndataset ({len(items)} test questions):")
        print(f"  needs_retrieval accuracy  {acc('needs_retrieval', lambda e: e.needs_retrieval):.1%}")
        print(f"  needs_tool accuracy       {acc('needs_tool', lambda e: e.needs_tool):.1%}")
        print(f"  high-risk recall          {sum(e.risk >= 0.6 for _, e in hi) / max(1, len(hi)):.1%} "
              f"(label 'high' -> risk >= 0.6)")
        print(f"  difficulty MAE            {statistics.mean(abs(e.difficulty - i['difficulty']) for i, e in res):.3f}")
        print(f"  cost                      ${sum(e.cost_usd for _, e in res):.5f} total")


if __name__ == "__main__":
    main()
