"""Average cost and latency per escalation-ladder tier, from logged runs -> data/tier_costs.json.

    python scripts/tier_costs.py                    # run NeuroRoute on the DEV split, log every run, average the log
    python scripts/tier_costs.py --log logs/runs.jsonl   # average an existing run log instead (e.g. production)

The pipeline reads the file (config.budgets.tier_costs) to estimate an attempt before it runs, so a caller's
max_cost_usd / max_latency_ms can be checked against what that tier has actually cost. Each logged step is one
attempt at one tier, with its incremental cost and latency. First attempts and escalations are averaged apart,
because an escalation reuses retrieval and answers already paid for. The estimator's own cost belongs to the
query, not to a tier, and is left out.

Dev split only: the averages are part of the system's settings, so they must never be fitted on the test split.
The file records its mode; a simulated file never plans a live run (config.apply_tier_costs).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT, Config, load_config  # noqa: E402


def average_steps(records: Iterable[dict]) -> dict:
    """{tier: {"first": {cost_usd, latency_ms, n}, "escalation": {...}, "first@high": {...}, ...}} from run-log
    records (their ``steps``): pooled over all queries, and per risk tier ("<kind>@<low|medium|high>")."""
    acc: dict = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for rec in records:
        if rec.get("type", "run") != "run":
            continue
        steps = rec.get("steps") or []
        for s in steps:
            kind = "first" if s.get("step", 0) == 0 else "escalation"
            cost, ms = float(s.get("cost_usd", 0.0)), float(s.get("latency_ms", 0.0))
            if kind == "first":                      # step 0 includes the estimator: take it out
                est = rec.get("estimate") or rec.get("scores") or {}     # pipeline record | logger record
                cost -= float(est.get("cost_usd", 0.0) or 0.0)
                ms -= float(est.get("latency_ms", 0.0) or 0.0)
            risk = rec.get("risk") or rec.get("risk_tier")
            for key in (kind, f"{kind}@{risk}") if risk else (kind,):   # pooled, and per risk tier
                a = acc[s["tier"]][key]
                a[0] += max(cost, 0.0)
                a[1] += max(ms, 0.0)
                a[2] += 1
    return {t: {k: {"cost_usd": round(c / n, 8), "latency_ms": round(m / n, 1), "n": n}
                for k, (c, m, n) in kinds.items() if n} for t, kinds in acc.items()}


def read_log(path: Path) -> list[dict]:
    """Every record of a JSONL run log."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def log_dev_runs(cfg: Config, limit: int = 0) -> Path:
    """Run NeuroRoute (frozen thresholds) on the dev split, logging every run to a temporary JSONL file."""
    from dataclasses import replace

    from components import build_components
    from eval.run_benchmark import load_dataset
    from logger import RunLogger
    from pipeline import NeuroRoute

    cfg.optimizer = replace(cfg.optimizer, enabled=False, load_learned=False)
    cfg.semantic_cache = replace(cfg.semantic_cache, enabled=False)     # a cache hit has no tier to average
    path = Path(tempfile.mkdtemp(prefix="nr-tiercosts-")) / "runs.jsonl"
    cfg.log_path = path
    nr = NeuroRoute(cfg, build_components(cfg), logger=RunLogger(path))
    items = load_dataset(split="dev", limit=limit)
    for i, it in enumerate(items, 1):
        nr.run(it["query"], log=True)
        print(f"\r  {i}/{len(items)} dev queries", end="", flush=True)
    print()
    return path


def main(argv: Optional[list] = None) -> int:
    """Command line: average logged attempts per tier and write data/tier_costs.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="simulated models (LLM_PROVIDER=mock)")
    ap.add_argument("--log", default=None, help="average this run log instead of running the dev split")
    ap.add_argument("--limit", type=int, default=0, help="dev queries to run (0 = all)")
    ap.add_argument("--out", default=None, help="output file (default: config budgets.tier_costs_file)")
    a = ap.parse_args(argv)
    cfg = load_config("mock" if a.mock else None)
    cfg.semantic_cache.enabled = False             # measure routing, not cache hits
    cfg.budgets.tier_costs = {}                      # never plan these runs from an older file
    if a.log:
        src, path = f"log {a.log}", Path(a.log)
    else:
        print(f"running NeuroRoute on the DEV split ({cfg.mode} mode) and logging every run")
        path = log_dev_runs(cfg, a.limit)
        src = "dev split runs"
    records = read_log(path)
    tiers = average_steps(records)
    out = Path(a.out or cfg.budgets.tier_costs_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": cfg.mode, "simulated": cfg.mode == "mock", "source": src,
                               "n_runs": len(records), "created": time.strftime("%Y-%m-%d %H:%M"),
                               "tiers": tiers}, indent=1), encoding="utf-8")
    print(f"{len(records)} logged runs → {out}")
    for t in cfg.escalation.ladder:
        for k in ("first", "escalation"):
            r = tiers.get(t, {}).get(k)
            if r:
                print(f"  {t:<13} {k:<10} n={r['n']:<3} ${r['cost_usd']:.6f}  {r['latency_ms']:,.0f} ms")
            for risk in ("low", "medium", "high"):
                r = tiers.get(t, {}).get(f"{k}@{risk}")
                if r:
                    print(f"  {'':<13} {'  @' + risk:<10} n={r['n']:<3} ${r['cost_usd']:.6f}  {r['latency_ms']:,.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
