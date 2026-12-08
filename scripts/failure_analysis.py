"""Worst NeuroRoute failures in results/per_query.csv, grouped by cause, with one fix per group.

    python scripts/failure_analysis.py            # → results/failure_analysis.md

per_query.csv only keeps the final answer, so each NeuroRoute row is re-run with the same configuration (tuned
thresholds, no online-learned ones; deterministic, and served from the LLM cache when live) to recover the steps,
retrieved chunks, calculator expressions and estimates. The re-run must reproduce every final answer, else the
script stops.

Failures (as asked): wrong AND confident (accepted at or above its risk tier's threshold), or escalated
unnecessarily (the first step's answer was already correct, and the escalation was triggered by low confidence;
escalations forced by the high-risk rule are policy, counted separately). Worst first: wrong-and-confident by
risk tier then confidence; then unnecessary escalations by the money they wasted (cost after the first step).

Cause, first match wins, from the first step's trace:
  tool extraction error   math question, the calculator ran, but its expression / value was wrong or failed
  retrieval miss          docs question, retrieval ran, but no retrieved chunk contains the expected answer
  estimator misjudged     the question needed docs or the calculator and the first graph didn't include it
  confidence overconfident  wrong answer accepted although the graph had what it needed
  confidence under-confident  right answer escalated: its confidence fell short of the threshold
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from config import ROOT, load_config  # noqa: E402

GROUPS = ["estimator misjudged", "confidence overconfident", "retrieval miss", "tool extraction error",
          "confidence under-confident"]


def gold_in(text: str, alts: list[str]) -> bool:
    """True when any accepted answer appears as whole words in the text."""
    t = text.lower()
    return any(re.search(rf"(?<![\w.]){re.escape(a.strip().lower())}(?![\w])", t) for a in alts if a.strip())


def analyse(per_query: Path, top: int = 15) -> dict:
    """Re-run NeuroRoute's queries, find wrong-and-confident and unnecessarily escalated ones, and attribute causes."""
    from components import build_components
    from eval.scoring import is_correct
    from pipeline import NeuroRoute

    pq = pd.read_csv(per_query)
    n = pq[pq["system"] == "neuroroute"].copy()
    simulated = bool(n.get("simulated", pd.Series([False])).astype(str).str.lower().eq("true").any())
    cfg = load_config("mock" if simulated else None)
    cfg.semantic_cache.enabled = False             # measure routing, not cache hits
    cfg.optimizer.enabled = cfg.optimizer.load_learned = False          # exactly as the benchmark ran
    comps = build_components(cfg)
    ds = {i["id"]: i for i in json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))}
    rows, mismatches, policy = [], [], 0
    for _, r in n.iterrows():
        res = NeuroRoute(cfg, comps).run(r["query"], log=False).to_dict()
        if (res["answer"] or "") != ("" if pd.isna(r["answer"]) else str(r["answer"])):
            mismatches.append(r["id"])
            continue
        it = ds[r["id"]]
        alts = [x.strip() for x in it["expected_answer"].split("|")]
        ok = lambda a: bool(a) and is_correct(a, alts[0], alts[1:], it["answer_type"])  # noqa: E731
        s0, ups = res["steps"][0], [d for d in res["escalations"] if d["escalate"]]
        wrong_conf = (not r["correct"]) and res["confidence"] >= res["threshold"]
        unnecessary = bool(r["correct"]) and ups and ok(s0["answer"]) and any("low_confidence" in d["trigger"] for d in ups)
        policy += bool(r["correct"]) and bool(ups) and ok(s0["answer"]) and not unnecessary
        if not (wrong_conf or unnecessary):
            continue
        t0 = [t for t in res["trace"] if t["step"] == 0]
        comp0 = {t["component"]: t for t in t0}
        is_math = it["answer_type"] == "numeric" and not it["needs_docs"] and it["tier"] == "moderate"
        # the trace trims chunk text (to keep logs small): re-run retrieval with the node's own parameters instead
        rag_node = next((nd for nd in res["graphs"][0]["nodes"] if nd["component"] == "rag"), None)
        chunks = comps["rag"].run(r["query"], dict(rag_node["params"]))["metadata"].get("chunks") or [] if rag_node else []
        calc = comp0.get("calculator")
        if is_math and calc and (calc.get("error") or not ok(str(calc["metadata"].get("value", calc["answer"])))):
            cause = "tool extraction error"
            ev = f"calculator: {calc['metadata'].get('expression') or '(none)'} = " \
                 f"{calc['metadata'].get('value') or calc.get('error') or calc['answer']} (expected {alts[0]})"
        elif it["needs_docs"] and "rag" in comp0 and not any(gold_in(c["text"], alts) for c in chunks):
            cause = "retrieval miss"
            ev = (f"retrieved {', '.join(c['source'] for c in chunks) or 'nothing'}; expected '{alts[0]}' is in none of them")
        elif wrong_conf and it["tier"] == "high_risk" and res["risk_category"] != "none" and res["risk_tier"] != "high":
            cause = "estimator misjudged"
            e = res["estimate"]
            ev = (f"{e['risk_category']} question scored risk {e['risk']:.2f} ({res['risk_tier']} tier, high needs "
                  f"{cfg.graph.risk_tier_high:.2f}), so the always-verify rule for high risk never fired; then accepted on "
                  f"self-reported signals alone ({res['confidence']:.2f} >= {res['threshold']:.2f})")
        elif (it["needs_docs"] and "rag" not in comp0) or (is_math and not calc):
            cause = "estimator misjudged"
            e = res["estimate"]
            ev = (f"needed {'retrieval' if it['needs_docs'] else 'the calculator'}; estimator p_retrieval "
                  f"{e['p_retrieval']:.2f}, p_tool {e['p_tool']:.2f}, difficulty {e['difficulty']:.2f} → first graph "
                  f"{s0['signature']}")
        elif wrong_conf:
            cause = "confidence overconfident"
            sig = {k: v.get("value") for k, v in (res.get("confidence_detail") or {}).get("signals", {}).items()}
            ev = "signals " + ", ".join(f"{k} {v:.2f}" for k, v in sig.items() if v is not None)
        else:
            cause = "confidence under-confident"
            ev = f"first answer right at confidence {s0['confidence']:.3f} < threshold {res['threshold']:.2f}"
        later = res["total_cost_usd"] - s0["cost_usd"]
        rows.append({"id": r["id"], "tier": r["tier"], "risk": res["risk_tier"], "query": r["query"],
                     "kind": "wrong & confident" if wrong_conf else "unnecessary escalation", "cause": cause,
                     "answer": res["answer"], "expected": alts[0], "first_answer": s0["answer"],
                     "confidence": res["confidence"], "first_conf": s0["confidence"], "threshold": res["threshold"],
                     "path": " → ".join(s["tier"] for s in res["steps"]), "cost": res["total_cost_usd"],
                     "wasted_cost": later if unnecessary else 0.0,
                     "wasted_ms": (res["total_latency_ms"] - s0["latency_ms"]) if unnecessary else 0.0, "evidence": ev})
    if mismatches:
        raise SystemExit(f"re-run doesn't reproduce {len(mismatches)} rows ({mismatches[:5]}): run the benchmark "
                         "again with the current config first")
    cols = ["id", "tier", "risk", "query", "kind", "cause", "answer", "expected", "first_answer", "confidence",
            "first_conf", "threshold", "path", "cost", "wasted_cost", "wasted_ms", "evidence"]
    df = pd.DataFrame(rows, columns=cols)          # keeps its columns when a run has no failures at all
    rank = {"high": 0, "medium": 1, "low": 2}
    wc = df[df["kind"] == "wrong & confident"].assign(_r=lambda d: d["risk"].map(rank)) \
        .sort_values(["_r", "confidence"], ascending=[True, False]).drop(columns="_r")
    ue = df[df["kind"] == "unnecessary escalation"].sort_values(["wasted_cost", "wasted_ms"], ascending=False)
    worst = pd.concat([wc, ue]).head(top)
    return {"all": df, "worst": worst, "n": len(n), "simulated": simulated, "policy_escalations": int(policy),
            "wrong_total": int((~n["correct"].astype(bool)).sum()), "split": str(n["split"].iloc[0]) if "split" in n else "?",
            "thresholds": dict(cfg.thresholds.accept), "tuned": cfg.tuned}


FIXES = {
    "estimator misjudged": None,       # filled in render(): depends on what the estimator missed
    "confidence overconfident": (
        "Don't accept on self-assessment alone. When the only available signals are the model's own (log-probs and "
        "self-reported confidence: no verifier, no grounding, no agreement), cap the confidence just below the risk "
        "tier's threshold so the query escalates, or run the cheap self-consistency check first. Add a lexical "
        "relevance check (does the answer mention the question's key terms?) as a cheap extra signal."),
    "retrieval miss": (
        "Retrieve more when the evidence looks weak: if the top similarity is under ~0.5 or the expected entity "
        "isn't in the chunks, re-query with the entity name (the multi-hop path already does this) and raise top_k "
        "for that query before answering."),
    "tool extraction error": (
        "Validate the extracted expression before trusting it: it must use the question's numbers, and an empty or "
        "unparseable expression on a numeric question should retry the extractor with a step-by-step prompt (or the "
        "medium model) instead of silently falling back to the bare LLM answer."),
    "confidence under-confident": None,  # filled in render()
}


def render(a: dict) -> str:
    """The failure analysis as markdown."""
    df, w = a["all"], a["worst"]
    ue = df[df["kind"] == "unnecessary escalation"]
    stamp = ("> ⚠️ **SIMULATED**: these failures come from an LLM_PROVIDER=mock run (deterministic simulated models), "
             "so they show how to read the system's failure modes, not real model behaviour. Re-run "
             "`python scripts/failure_analysis.py` after a live benchmark.\n\n" if a["simulated"] else "")
    th = a["thresholds"]
    tuned = (a["tuned"] or {}).get("params") or {}
    lines = [f"# NeuroRoute failure analysis\n\n{stamp}Source: `results/per_query.csv` ({a['split']} split, "
             f"{a['n']} NeuroRoute queries). Thresholds in force: low {th['low']:.2f}, medium {th['medium']:.2f}, "
             f"high {th['high']:.2f}" + (" (tuned on dev)" if tuned else "") + ". Generated by "
             "`scripts/failure_analysis.py`, which re-runs each query with the same configuration to recover its "
             "trace (all final answers reproduced exactly).\n",
             "## What counts as a failure\n",
             "* **Wrong and confident**: a wrong answer accepted at or above its risk tier's threshold.",
             "* **Escalated unnecessarily**: the first step's answer was already correct, and the escalation was "
             "triggered by low confidence.",
             f"\nFound: **{int((df['kind'] == 'wrong & confident').sum())}** wrong-and-confident and **{len(ue)}** "
             f"unnecessary escalations. Not counted: {a['wrong_total'] - int((df['kind'] == 'wrong & confident').sum())} "
             f"other wrong answers that were below the threshold (returned flagged as low-confidence, not presented "
             f"as confident), and {a['policy_escalations']} escalations of already-correct answers forced by the "
             "high-risk rule (always verify high risk): that's policy, not a misroute.\n",
             f"Unnecessary escalations cost ${ue['wasted_cost'].sum():.4f} and {ue['wasted_ms'].sum() / 1000:.1f} s in "
             f"total (${ue['wasted_cost'].sum() / a['n'] * 1000:.3f} per 1,000 queries and "
             f"{ue['wasted_ms'].sum() / a['n']:.0f} ms per query on average).\n",
             "## The 15 worst\n",
             "Wrong-and-confident first (high risk first, then by confidence), then unnecessary escalations by the "
             "money they wasted.\n",
             "| # | ID | Tier | Failure | Cause | Query | Answer (expected) | Conf. / threshold | Path | Wasted |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(w.iterrows(), 1):
        q = r["query"] if len(r["query"]) <= 70 else r["query"][:69] + "…"
        ans = str(r["answer"]) if len(str(r["answer"])) <= 40 else str(r["answer"])[:39] + "…"
        conf = r["confidence"] if r["kind"].startswith("wrong") else r["first_conf"]
        wasted = f"${r['wasted_cost']:.5f}, {r['wasted_ms']:.0f} ms" if r["wasted_cost"] else "–"
        lines.append(f"| {i} | {r['id']} | {r['tier'].replace('_', '-')} | {r['kind']} | {r['cause']} | {q} | "
                     f"{ans} ({r['expected']}) | {conf:.3f} / {r['threshold']:.2f} | {r['path']} | {wasted} |")
    lines.append("\n## By cause, with one fix each\n")
    counts_all = df.groupby("cause").size().to_dict()
    counts_top = w.groupby("cause").size().to_dict()
    for g in GROUPS:
        sub = w[w["cause"] == g]
        n_all = counts_all.get(g, 0)
        title = g[0].upper() + g[1:]
        extra = (" *(not one of the four requested groups; the data needed it)*" if g == "confidence under-confident"
                 else "")
        lines.append(f"### {title}: {counts_top.get(g, 0)} of the 15 ({n_all} of all {len(df)} failures){extra}\n")
        if g == "confidence overconfident" and n_all == 0:
            contrib = df[(df["kind"] == "wrong & confident") & df["evidence"].str.contains("self-reported")]
            if len(contrib):
                lines.append(f"No case where it is the *primary* cause, but it contributed to {len(contrib)}: ")
                for _, r in contrib.iterrows():
                    lines.append(f"* **{r['id']}** answered “{str(r['answer'])[:60]}…” (expected “{r['expected']}”) and was "
                                 f"accepted at {r['confidence']:.2f} with no independent signal behind it")
                lines.append(f"\n**Fix:** {FIXES[g]}\n")
                continue
        if sub.empty and n_all == 0:
            lines.append("No failures of this kind in this run, so there is nothing to fix from this evidence.\n")
            continue
        for _, r in (sub if not sub.empty else df[df["cause"] == g]).head(4).iterrows():
            lines.append(f"* **{r['id']}** {r['query'][:90]}{'…' if len(r['query']) > 90 else ''}: {r['evidence']}")
        fix = FIXES.get(g)
        if g == "estimator misjudged":
            risk = df[(df["cause"] == g) & df["evidence"].str.contains("risk")]
            tool = df[(df["cause"] == g) & df["evidence"].str.contains("calculator")]
            ptool = [float(x) for x in tool["evidence"].str.extract(r"p_tool ([0-9.]+)")[0].dropna()]
            near = sum(0.4 <= p < 0.5 for p in ptool)
            parts = []
            if len(tool):
                parts.append(f"{len(tool)} word problems went to the small model without the calculator"
                             + (f"; {near} of them had p_tool between 0.40 and 0.50, just under the 0.50 flag threshold"
                                if near else ""))
            if len(risk):
                cats = ", ".join(sorted(set(risk["evidence"].str.extract(r"^(\w+) question")[0].dropna())))
                parts.append(f"{len(risk)} {cats} question{'s' if len(risk) > 1 else ''} scored just under the "
                             "high-risk cut")
            fix = ("Teach the estimator the two patterns it misses. " + "; ".join(parts) + ". Add a word-problem cue to "
                   "the tool heuristic (two or more numbers plus a quantity question: how many / how much / total / "
                   "each / per) and give tool planning its own lower threshold (~0.40) instead of the shared 0.50; "
                   "and let a named risk category (medical / legal / financial) from the keyword rules floor the risk "
                   "at the high tier instead of being averaged down by a classifier that says 'none'.")
        if g == "confidence under-confident":
            lo, hi = ue["first_conf"].min(), ue["first_conf"].max()
            fix = (f"All {len(ue)} unnecessary escalations (the {n_all} here plus those attributed to other causes) had "
                   f"first-step confidence between {lo:.2f} and {hi:.2f}: "
                   f"right answers just under the {th['low']:.2f} low-risk threshold"
                   + (f", which dev tuning raised from 0.70 to {th['low']:.2f}" if tuned.get("accept.low") else "")
                   + ". Lower the low-risk threshold back toward 0.85, or make it conditional: keep 0.90 only when no "
                   "independent signal (verifier, grounding, calculator) agrees, and accept at 0.80 when one does. "
                   "Re-tune on dev with that rule (`scripts/tune.py`); don't adjust it by looking at these test cases.")
        lines.append(f"\n**Fix:** {fix}\n")
    lines.append("## Method notes\n")
    lines.append("* Cause is decided from the first step's trace, first match wins: tool extraction error, retrieval "
                 "miss, estimator misjudged (a needed component or the high-risk tier was missed), confidence "
                 "overconfident (wrong but accepted), confidence under-confident (right but escalated).")
    lines.append("* Retrieval is re-run with the graph node's parameters, because the trace trims chunk text.")
    lines.append("* Fixes are suggestions. Any threshold change should be re-tuned on the dev split and judged on "
                 "test, not tuned against the cases in this file.")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Command line: write results/failure_analysis.md."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-query", default=str(ROOT / "results" / "per_query.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "failure_analysis.md"))
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    res = analyse(Path(a.per_query), a.top)
    Path(a.out).write_text(render(res), encoding="utf-8")
    df = res["all"]
    print(f"{len(df)} failures ({int((df['kind'] == 'wrong & confident').sum())} wrong & confident, "
          f"{int((df['kind'] == 'unnecessary escalation').sum())} unnecessary escalations) → {a.out}")
    for g, n in df.groupby("cause").size().items():
        print(f"  {g:<28} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
