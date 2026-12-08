"""Every rung of the escalation ladder, run once on every question: the table the learned router trains on and the
contextual bandit is scored against.

    python eval/tier_outcomes.py --mock                  # all questions (dev + test) -> results/tier_outcomes.csv

For each question the estimator runs once (its features and its own cost are kept), then each rung
(small, rag_medium, large, multi_verify) runs as a one-shot graph from router/graph_builder.build_tier, with the
same executor and confidence check NeuroRoute uses, but no escalation. One row per (question, rung):

    id, split, tier (difficulty tier of the question), source, rung, correct, cost_usd, latency_ms, confidence,
    met_threshold, router_cost_usd, router_latency_ms, plus the estimator's features (f_*)

Because every rung's outcome is known for every question, the best rung per question (the oracle) is known too:
that is what makes the bandit's regret exact, and lets the learned router's whole cost / accuracy curve be traced
on the test split without rerunning anything. In mock mode every outcome is SIMULATED (components/simulator.py).
"""
from __future__ import annotations

import argparse
import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config, load_config  # noqa: E402

OUT = ROOT / "results" / "tier_outcomes.csv"


RULE_RUNGS = ("small", "rag_medium", "large", "multi_verify")


def features(est: Any, query: str, rule_rung: Optional[str] = None) -> dict:
    """The learned router's inputs: the estimator's scores, a few plain facts about the query text, and the rung the
    rule-based graph builder would start at (so the model learns when to depart from the rules, not the rules)."""
    import re

    from router.estimator import entity_lexicon
    from config import CONFIG

    cat = est.risk_category
    lex = entity_lexicon(str(CONFIG.rag.docs_dir))
    ql = query.lower()
    return {
        "f_difficulty": est.difficulty, "f_risk": est.risk, "f_p_retrieval": est.p_retrieval, "f_p_tool": est.p_tool,
        "f_p_vision": est.p_vision, "f_needs_retrieval": float(est.needs_retrieval),
        "f_needs_tool": float(est.needs_tool), "f_needs_vision": float(est.needs_vision),
        "f_risk_medical": float(cat == "medical"), "f_risk_legal": float(cat == "legal"),
        "f_risk_financial": float(cat == "financial"), "f_risk_other": float(cat == "other"),
        "f_words": min(len(query.split()), 200) / 50.0,
        "f_numbers": min(len(re.findall(r"\d+(?:\.\d+)?", query)), 10) / 5.0,
        "f_entities": float(sum(1 for e in lex if e.lower() in ql)),
        **{f"f_rule_{t}": float(rule_rung == t) for t in RULE_RUNGS},
    }


def rule_rung(nr: Any, query: str, est: Any) -> str:
    """The rung the rule-based graph builder starts this query at (after the high-risk planning rule)."""
    g = nr.builder.build(query, est, False)
    tier = nr.builder.tier_of(g)
    planned = nr._plan_high_risk(query, est, g, tier, False)
    return planned[1] if planned is not None else tier


def frozen(cfg: Config) -> Config:
    """The benchmark's NeuroRoute settings: no online learning, no learned thresholds, no semantic cache."""
    c = copy.deepcopy(cfg)
    c.optimizer = replace(c.optimizer, enabled=False, load_learned=False)
    c.semantic_cache = replace(c.semantic_cache, enabled=False)
    return c


def outcomes_for(item: dict, nr: Any, rungs: list[str], split: str) -> list[dict]:
    """Run every rung once on one question; one row per rung."""
    from eval.scoring import score_item
    from router.budget import assign_budget

    q = item["query"]
    est = nr.estimator.estimate(q, False)
    feats = features(est, q, rule_rung(nr, q, est))
    thr = nr.policy.threshold(est.risk_tier)
    rows = []
    for rung in rungs:
        g = nr.builder.build_tier(q, est, rung, False)
        g.budget = assign_budget(est.difficulty, est.risk, est.risk_tier, g.expected_cost_usd, g.expected_latency_ms,
                                 nr.cfg).to_dict()
        r = nr.executor.run(g, log=False, charge_estimator=False)
        sc = score_item(item, r.answer, judge=True, cfg=nr.cfg)
        rows.append({"id": item["id"], "split": split, "tier": item["tier"], "source": item.get("source", "own"),
                     "rung": rung, "correct": bool(sc.correct), "cost_usd": r.total_cost_usd,
                     "latency_ms": r.total_latency_ms, "confidence": r.confidence,
                     "met_threshold": r.confidence >= thr, "risk_tier": est.risk_tier,
                     "router_cost_usd": est.cost_usd, "router_latency_ms": est.latency_ms, **feats})
    return rows


def tier_outcomes(cfg: Config, items: list[dict], components: Optional[dict] = None, workers: int = 4) -> pd.DataFrame:
    """The table for ``items`` (each item needs id, query, tier, expected_answer, answer_type; split from splits.json
    unless the item says)."""
    from components import build_components
    from eval.splits import load_split
    from pipeline import NeuroRoute

    c = frozen(cfg)
    comps = components if components is not None else build_components(c)
    split_of = {}
    try:
        s = load_split()
        split_of = {i: "dev" for i in s.get("dev", [])} | {i: "test" for i in s.get("test", [])}
    except (OSError, ValueError):
        pass
    rungs = list(c.escalation.ladder)

    def one(it: dict) -> list[dict]:
        nr = NeuroRoute(c, comps)               # one per worker call: the executor keeps per-run state
        return outcomes_for(it, nr, rungs, it.get("split") or split_of.get(it["id"], "all"))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = [r for rs in ex.map(one, items) for r in rs]
    return pd.DataFrame(rows)


def main(argv: Optional[list] = None) -> int:
    """Command line: write results/tier_outcomes.csv for the dataset (and any public subsets)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--public", action="store_true", help="also the public benchmark subsets (eval/public/)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from eval.run_benchmark import load_dataset

    cfg = load_config("mock" if a.mock else None)
    items = load_dataset()
    if a.public:
        from eval.public import load_public

        items += load_public()
    df = tier_outcomes(cfg, items)
    df["simulated"] = cfg.mode == "mock"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    acc = df.pivot_table(index="rung", columns="split", values="correct", aggfunc="mean")
    print(f"{df['id'].nunique()} questions × {df['rung'].nunique()} rungs -> {a.out}"
          f"{'  (SIMULATED)' if cfg.mode == 'mock' else ''}\n{acc.round(3)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
