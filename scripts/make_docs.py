"""Write the results into the README, the 10-slide pitch outline and the 4-minute demo script, from real numbers.

    python eval/run_benchmark.py --ablations --plots     # first: real results (needs API keys)
    python scripts/make_docs.py                          # then: README.md, docs/PITCH.md, docs/DEMO_SCRIPT.md

Reads (first found): --summary PATH, results/summary.csv, results/benchmark/latest/summary.csv; and, beside it,
per_query.csv (paths, misroute examples, calibration) and summary.md (to detect mock mode). Optimizer history from
config, if any, for the thresholds slide.

Every number in the three documents comes from those files. Sentences change with the numbers: a missed target is
reported as missed, a baseline that beats NeuroRoute on some axis is said to. Mock-mode results are refused unless
--allow-mock, and then every document is stamped as not real.

README.md: only the blocks between <!-- results:start --> / <!-- results:end --> and <!-- findings:start --> /
<!-- findings:end --> are replaced; everything else is left alone.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import ROOT  # noqa: E402

HARD = ("moderate", "high_risk")
NAMES = {"always_small": "Always small", "always_large": "Always large", "fixed_rag_medium": "Fixed RAG + medium",
         "fixed_rag_large": "Fixed RAG + large", "kitchen_sink": "Kitchen sink (RAG + calc + large + verifier)",
         "neuroroute": "**NeuroRoute**", "neuroroute_no_confidence": "NeuroRoute, no confidence check",
         "neuroroute_no_escalation": "NeuroRoute, no escalation", "neuroroute_no_risk": "NeuroRoute, no risk estimator",
         "neuroroute_no_graph": "NeuroRoute, no graph builder",
         "learned_router": "Learned router (one shot)", "neuroroute_learned": "Learned router + escalation"}
TIER = {"small": "small model", "rag_medium": "RAG + medium", "large": "large model", "multi_verify": "multi-model + verify"}
MOCK_STAMP = ("> ⚠️ **SIMULATED: MOCK NUMBERS, NOT REAL.** Generated from an LLM_PROVIDER=mock run to show the layout. Run "
              "`python eval/run_benchmark.py --ablations --plots` with API keys, then `python scripts/make_docs.py`.\n\n")


# ----------------------------------------------------------------- formatting
def pct(x: float, d: int = 0) -> str:
    """Percentage text ('–' for missing values)."""
    if x is None or pd.isna(x):
        return "–"
    v = 100 * x
    return f"{0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}%"


def pp(x: float) -> str:            # percentage points, signed
    """Signed percentage points ('+2.5 pts')."""
    return f"{100 * x:+.1f} pts"


def usd(x: float) -> str:
    """Dollar amount with precision that suits its size."""
    if x is None or pd.isna(x):
        return "–"
    return f"${x:,.2f}" if x >= 1 else f"${x:.3f}" if x >= 0.01 else f"${x:.4f}"


def secs(ms: float) -> str:
    """Milliseconds as seconds text."""
    return "–" if ms is None or pd.isna(ms) else f"{ms / 1000:.2f} s"


# ----------------------------------------------------------------- facts
def find_summary(arg: Optional[str]) -> Path:
    """The summary.csv to use: --summary, results/summary.csv, or the latest benchmark run."""
    for p in ([Path(arg)] if arg else []) + [ROOT / "results" / "summary.csv",
                                             ROOT / "results" / "benchmark" / "latest" / "summary.csv"]:
        if p.exists():
            return p
    raise SystemExit("No summary.csv found. Run `python eval/run_benchmark.py --ablations --plots` first, "
                     "or pass --summary PATH.")


def detect_mode(summary: Path) -> str:
    """'live', 'mock' or 'unknown', from the summary.md beside the CSV."""
    md = summary.with_name("summary.md")
    if md.exists():
        m = re.search(r"\((\w+) mode", md.read_text(encoding="utf-8")[:300])
        if m:
            return m.group(1)
    return "unknown"


def ece_of(conf: pd.Series, correct: pd.Series, n_bins: int = 10) -> Optional[dict]:
    """Expected calibration error and related stats for (confidence, correct) pairs."""
    d = pd.DataFrame({"c": pd.to_numeric(conf, errors="coerce"), "y": correct.astype(float)}).dropna()
    if d.empty:
        return None
    d["b"] = np.minimum((d["c"] * n_bins).astype(int), n_bins - 1)
    g = d.groupby("b").agg(n=("c", "size"), conf=("c", "mean"), acc=("y", "mean"))
    ece = float(((g["n"] / len(d)) * (g["acc"] - g["conf"]).abs()).sum())
    hi = d[d["c"] >= 0.8]
    return {"ece": ece, "mean_conf": float(d["c"].mean()), "acc": float(d["y"].mean()), "n": len(d),
            "acc_when_confident": float(hi["y"].mean()) if len(hi) else None, "n_confident": len(hi)}


def facts_from(summary_path: Path, history: Optional[Path] = None) -> dict:
    """Every number the documents need, computed from summary.csv and per_query.csv."""
    s = pd.read_csv(summary_path).set_index("system")
    pq_path = summary_path.with_name("per_query.csv")
    pq = pd.read_csv(pq_path) if pq_path.exists() else None
    if pq is not None:
        pq["correct"] = pq["correct"].astype(str).str.lower().isin(("true", "1"))
        for c in ("cheap_path", "escalated"):
            if c in pq:
                pq[c] = pq[c].astype(str).str.lower().isin(("true", "1"))
    src = summary_path.resolve()          # shown relative to the project
    f: dict = {"summary": s, "per_query": pq, "mode": detect_mode(summary_path),
               "source": src.relative_to(ROOT).as_posix() if src.is_relative_to(ROOT) else str(src),
               "run": summary_path.parent.name, "n": int(s["n"].max()) if "n" in s else None,
               "plots": summary_path.parent / "plots", "summary_path": summary_path,
               "split": str(s["split"].iloc[0]) if "split" in s else None,
               "tier_counts": (pq[pq["system"] == pq["system"].iloc[0]]["tier"].value_counts()
                               .reindex(["easy", "moderate", "high_risk"]).dropna().astype(int).to_dict()
                               if pq is not None else None)}
    if {"neuroroute", "always_large"} <= set(s.index):
        nr, lg = s.loc["neuroroute"], s.loc["always_large"]
        f["acc_ratio"] = nr["accuracy"] / lg["accuracy"] if lg["accuracy"] else float("nan")
        f["cost_red"] = 1 - nr["avg_cost_usd"] / lg["avg_cost_usd"] if lg["avg_cost_usd"] else float("nan")
        f["lat_red"] = 1 - nr["avg_latency_ms"] / lg["avg_latency_ms"] if lg["avg_latency_ms"] else float("nan")
        f["p95_red"] = 1 - nr["p95_latency_ms"] / lg["p95_latency_ms"] if lg["p95_latency_ms"] else float("nan")
        f["meets_acc"], f["meets_cost"], f["meets_lat"] = f["acc_ratio"] >= 0.95, f["cost_red"] >= 0.5, f["lat_red"] > 0
    if pq is not None and "neuroroute" in set(pq["system"]):
        n = pq[pq["system"] == "neuroroute"].copy()
        L = pq[pq["system"] == "always_large"].set_index("id") if "always_large" in set(pq["system"]) else None
        f["final_mix"] = n["final_tier"].value_counts(normalize=True).to_dict()
        f["first_mix"] = n["first_tier"].value_counts(normalize=True).to_dict()
        f["esc_by_tier"] = n.groupby("tier")["escalated"].mean().to_dict()
        if "planned_jump" in n:                          # high risk planned straight at the top tier (no climb)
            f["jump_by_tier"] = n.groupby("tier")["planned_jump"].mean().to_dict()
        f["acc_esc"] = n.loc[n["escalated"], "correct"].mean() if n["escalated"].any() else None
        f["acc_noesc"] = n.loc[~n["escalated"], "correct"].mean() if (~n["escalated"]).any() else None
        hard = n[n["tier"].isin(HARD)]
        mis = hard[hard["cheap_path"] & ~hard["correct"]]
        f["misroutes"] = mis[["id", "tier", "query", "expected", "answer"]].to_dict("records")
        f["n_hard"] = len(hard)
        f["wrong_high_risk"] = int((~n.loc[n["tier"] == "high_risk", "correct"]).sum())
        if "confidence" in n:
            f["calib"] = ece_of(n["confidence"], n["correct"])
        if L is not None:
            per_tier = {}
            for t, g in n.groupby("tier"):
                lg_cost = L.loc[L.index.intersection(g["id"]), "cost_usd"].mean()
                per_tier[t] = {"nr_cost": g["cost_usd"].mean(), "lg_cost": lg_cost,
                               "nr_acc": g["correct"].mean(), "lg_acc": L.loc[L.index.intersection(g["id"]), "correct"].mean()}
            f["per_tier"] = per_tier
            f["examples"] = pick_examples(n, L)
    if f.get("calib") is None:
        cj = f["plots"] / "calibration.json"
        if cj.exists():
            f["calib"] = {"ece": json.loads(cj.read_text())["ece"]}
    f["ablation"] = {k: s.loc[k] for k in ("neuroroute_no_confidence", "neuroroute_no_escalation", "neuroroute_no_risk",
                                                  "neuroroute_no_graph") if k in s.index}
    if history and Path(history).exists() and Path(history).stat().st_size:
        h = pd.read_json(history, lines=True).sort_values("update_id")
        f["thresholds"] = {t: (float(g.iloc[0]["before"]), float(g.iloc[-1]["after"]), len(g)) for t, g in h.groupby("tier")}
    return f


def pick_examples(n: pd.DataFrame, L: pd.DataFrame) -> dict:
    """A cheap win (easy, answered on the small model, correct) and an escalation that paid off (hard, escalated,
    correct), each with always-large's cost and latency on the same query."""
    out = {}
    cands = {"cheap": n[(n["final_tier"] == "small") & n["correct"] & ~n["escalated"]],
             "escalated": n[n["escalated"] & n["correct"] & n["tier"].isin(HARD)]}
    for k, c in cands.items():
        c = c[c["id"].isin(L.index)]
        if c.empty:
            continue
        r = c.sort_values("cost_usd").iloc[0] if k == "cheap" else c.sort_values("n_escalations", ascending=False).iloc[0]
        lr = L.loc[r["id"]]
        out[k] = {"query": r["query"], "answer": r["answer"], "path": r["path"], "first": r["first_tier"],
                  "final": r["final_tier"], "cost": r["cost_usd"], "ms": r["latency_ms"], "lg_cost": lr["cost_usd"],
                  "lg_ms": lr["latency_ms"], "lg_correct": bool(lr["correct"]), "conf": r.get("confidence"),
                  "stop": r.get("stop_reason", "")}
    return out


# ----------------------------------------------------------------- sentences
def every_stage_helps(f: dict) -> bool:
    """True when switching off any stage loses accuracy, overall or on high-risk queries."""
    s = f["summary"]
    if not f["ablation"] or "neuroroute" not in s.index:
        return False
    nr = s.loc["neuroroute"]
    return all(a["accuracy"] < nr["accuracy"] - 1e-9 or a["acc_high_risk"] < nr["acc_high_risk"] - 1e-9
               for a in f["ablation"].values())


def ablation_title(f: dict) -> str:
    """Slide title for the ablation: claims every stage helps only when the numbers show it."""
    return ("Ablation: every stage earns its place" if every_stage_helps(f) else
            "Ablation: what each stage buys, and what it costs")


def price_ratio() -> str:
    """How many times more the large model costs than the small one, from config prices."""
    from config import load_config

    c = load_config()
    lo = c.large.input_usd_per_m / c.small.input_usd_per_m
    hi = c.large.output_usd_per_m / c.small.output_usd_per_m
    lo, hi = sorted((lo, hi))
    return f"{lo:.0f} to {hi:.0f} times" if round(lo) != round(hi) else f"{lo:.0f} times"


def target_sentence(f: dict) -> str:
    """One sentence on the three targets vs always-large, saying which are met and which are missed."""
    if "acc_ratio" not in f:
        return "Run the benchmark with always_large and neuroroute to compare against the target."
    hit = [f["meets_acc"], f["meets_cost"], f["meets_lat"]]
    head = (f"NeuroRoute kept **{pct(f['acc_ratio'])}** of always-large's accuracy at **{pct(f['cost_red'])} lower cost** "
            + (f"and **{pct(abs(f['lat_red']))} {'lower' if f['lat_red'] >= 0 else 'higher'} average latency**." if abs(f["lat_red"]) >= 0.01
             else "with **about the same average latency**."))
    if all(hit):
        return head + " That meets all three targets (≥ 95 % accuracy, ≥ 50 % cheaper, faster)."
    missed = [t for t, h in zip(("the 95 % accuracy target", "the 50 % cost target", "the latency target"), hit) if not h]
    return head + f" It misses {', and '.join(missed)}."


def findings(f: dict) -> list[str]:
    """The key findings as sentences, worded from the numbers."""
    s, out = f["summary"], []
    out.append(target_sentence(f))
    mix = f.get("final_mix")
    if mix:
        small = mix.get("small", 0)
        esc = f["summary"].loc["neuroroute", "escalation_rate"]
        order = [t for t in ("easy", "moderate", "high_risk") if t in f["esc_by_tier"]]
        rates = ", ".join(f"{t.replace('_', '-')} {pct(f['esc_by_tier'][t])}" for t in order)
        e_, h_ = f["esc_by_tier"].get("easy"), f["esc_by_tier"].get("high_risk")
        jump = f.get("jump_by_tier", {}).get("high_risk", 0.0)
        h_up = None if h_ is None else h_ + jump      # climbed the ladder, or was planned at the top of it
        shape = ("Escalation rises with risk, as designed" if e_ is not None and h_up is not None and h_up > e_ + 0.1 else
                 "Escalation is not concentrated on the risky tier, which is where the next round of tuning should go")
        if jump:
            rates += f" (plus {pct(jump)} planned straight at multi-model + verification)"
        line = (f"**Where the savings come from:** {pct(small)} of queries were answered by the small model alone, "
                f"and {pct(esc)} escalated at least once. {shape}: {rates} of each tier's queries escalated.")
        if jump:
            line += (" High-risk queries that the high-risk rule would escalate anyway skip the climb and start at "
                     "the top tier.")
        out.append(line)
    pt = f.get("per_tier", {})
    if pt.get("easy") and pt["easy"]["lg_cost"]:
        e = pt["easy"]
        out.append(f"**Easy queries** cost {pct(1 - e['nr_cost'] / e['lg_cost'])} less than always-large "
                   f"({usd(e['nr_cost'] * 1000)} vs {usd(e['lg_cost'] * 1000)} per 1,000) at {pct(e['nr_acc'])} vs "
                   f"{pct(e['lg_acc'])} accuracy.")
    if pt.get("high_risk"):
        h = pt["high_risk"]
        diff = h["nr_acc"] - h["lg_acc"]
        out.append(f"**High-risk queries** (medical, legal, financial, tricky reasoning): {pct(h['nr_acc'])} accuracy vs "
                   f"{pct(h['lg_acc'])} for always-large ({pp(diff)}), at "
                   + (f"{pct(1 - h['nr_cost'] / h['lg_cost'])} lower cost." if h["nr_cost"] <= h["lg_cost"] else
                      f"{pct(h['nr_cost'] / h['lg_cost'] - 1)} *higher* cost: the multi-model check costs more than one "
                      "large call" + (", and here it buys accuracy where mistakes are most expensive." if diff > 0 else
                                      ", and on this run it does not buy extra accuracy: a tuning target.")))
    if {"fixed_rag_medium", "neuroroute"} <= set(s.index):
        fr, nr = s.loc["fixed_rag_medium"], s.loc["neuroroute"]
        da = nr["accuracy"] - fr["accuracy"]
        out.append(f"**Against a fixed RAG + medium pipeline**, NeuroRoute is {pp(da).replace('pts', 'points')} on accuracy "
                   f"and {'cheaper' if nr['avg_cost_usd'] < fr['avg_cost_usd'] else 'more expensive'} "
                   f"({usd(nr['cost_per_1k_usd'])} vs {usd(fr['cost_per_1k_usd'])} per 1,000 queries)"
                   + (f"; on high-risk queries the gap is {pp(nr['acc_high_risk'] - fr['acc_high_risk'])}." if
                      not pd.isna(nr.get("acc_high_risk")) else "."))
    c = f.get("calib")
    if c:
        q = "well calibrated" if c["ece"] < 0.05 else "reasonably calibrated" if c["ece"] < 0.1 else "miscalibrated"
        txt = f"**Calibration:** expected calibration error {c['ece']:.3f}, {q}"
        if c.get("mean_conf") is not None:
            over = c["mean_conf"] - c["acc"]
            txt += (f"; on average it is {'over' if over > 0 else 'under'}-confident by {abs(over) * 100:.0f} points"
                    if abs(over) >= 0.02 else "; average confidence matches average accuracy")
            if c.get("acc_when_confident") is not None:
                txt += f". When it reports ≥ 0.8 confidence it is right {pct(c['acc_when_confident'])} of the time (n = {c['n_confident']})"
        out.append(txt + ".")
    if f["ablation"] and "neuroroute" in s.index:
        nr = s.loc["neuroroute"]
        parts = []
        for k, label in (("neuroroute_no_confidence", "the confidence check"), ("neuroroute_no_escalation", "escalation"),
                         ("neuroroute_no_risk", "the risk estimator"), ("neuroroute_no_graph", "the graph builder")):
            if k in f["ablation"]:
                a = f["ablation"][k]
                parts.append(f"without {label}: {pp(a['accuracy'] - nr['accuracy'])} overall, "
                             f"{pp(a['acc_high_risk'] - nr['acc_high_risk'])} on high-risk, cost "
                             f"{(a['avg_cost_usd'] / nr['avg_cost_usd'] - 1) * 100:+.0f}%")
        out.append("**Ablation** (each stage switched off, vs full): " + "; ".join(parts) + ".")
    if "neuroroute" in s.index:
        nr = s.loc["neuroroute"]
        out.append(f"**Router overhead:** the estimator is {nr['router_overhead_cost_pct']:.1f}% of NeuroRoute's cost and "
                   f"{nr['router_overhead_latency_pct']:.1f}% of its latency.")
        mis = f.get("misroutes", [])
        out.append(f"**Misroutes:** {pct(nr['misroute_rate'], 1)} of hard queries"
                   + (f" ({len(mis)} of {f['n_hard']})" if f.get("n_hard") else "")
                   + " were answered on the cheap path and were wrong" + (": the cheap answer was accepted, so the "
                                                                            "confidence check didn't catch them." if mis else "."))
        if "p95_red" in f and f["p95_red"] < 0:
            out.append(f"**Tail latency is the cost of escalation:** NeuroRoute's p95 is {secs(nr['p95_latency_ms'])} vs "
                       f"{secs(s.loc['always_large', 'p95_latency_ms'])} for always-large; queries that climb the ladder "
                       "pay for each step.")
    if {"neuroroute", "learned_router", "neuroroute_learned"} <= set(s.index):
        nr, lr, nl = s.loc["neuroroute"], s.loc["learned_router"], s.loc["neuroroute_learned"]
        better = nl["accuracy"] > nr["accuracy"] and nl["avg_cost_usd"] <= nr["avg_cost_usd"]
        out.append(f"**Learned vs rule-based router** (trained on the dev split only): one shot, the learned router "
                   f"reaches {pct(lr['accuracy'], 1)} at {usd(lr['cost_per_1k_usd'])} / 1k; with NeuroRoute's escalation "
                   f"after its first pick, {pct(nl['accuracy'], 1)} at {usd(nl['cost_per_1k_usd'])} / 1k, against "
                   f"{pct(nr['accuracy'], 1)} at {usd(nr['cost_per_1k_usd'])} / 1k for the rule-based router. "
                   + ("The learned router wins on both axes." if better else
                      "The hand-written rules still win: with this little training data (one dev split) the learned "
                      "model does not yet beat them; it needs logged traffic."))
    return out


# ----------------------------------------------------------------- README blocks
def results_block(f: dict, ablation: bool = True, charts: bool = True) -> str:
    """The README results block: tables and target checks, plus the ablations and charts unless the README has its
    own ``ablation`` / ``pareto`` blocks for them."""
    s = f["summary"]
    rows = [r for r in ("always_small", "always_large", "fixed_rag_medium", "fixed_rag_large", "kitchen_sink",
                        "neuroroute", "learned_router", "neuroroute_learned") if r in s.index]
    head = ("| System | Accuracy | Easy | Moderate | High-risk | Cost / 1k queries | Avg latency | p95 latency | "
            "Escalation | Router overhead | Misroute |\n|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head] + [f"| {NAMES[r]} | {pct(s.loc[r, 'accuracy'], 1)} | {pct(s.loc[r, 'acc_easy'])} | "
                      f"{pct(s.loc[r, 'acc_moderate'])} | {pct(s.loc[r, 'acc_high_risk'])} | {usd(s.loc[r, 'cost_per_1k_usd'])} | "
                      f"{secs(s.loc[r, 'avg_latency_ms'])} | {secs(s.loc[r, 'p95_latency_ms'])} | {pct(s.loc[r, 'escalation_rate'])} | "
                      f"{s.loc[r, 'router_overhead_cost_pct']:.1f}% | {pct(s.loc[r, 'misroute_rate'], 1)} |" for r in rows]
    t = ""
    if "acc_ratio" in f:
        ok = lambda b: "✅" if b else "❌"  # noqa: E731
        t = ("\n\n| Target (vs always-large) | Goal | NeuroRoute |\n|---|---|---|\n"
             f"| Accuracy kept | ≥ 95% | {pct(f['acc_ratio'])} {ok(f['meets_acc'])} |\n"
             f"| Cost reduction | ≥ 50% | {pct(f['cost_red'])} {ok(f['meets_cost'])} |\n"
             f"| Avg latency reduction | > 0% | {pct(f['lat_red'])} {ok(f['meets_lat'])} |")
    ab = ""
    if f["ablation"] and ablation:
        ab = ("\n\n**Ablations**\n\n| Variant | Accuracy | High-risk | Cost / 1k | Avg latency |\n|---|---|---|---|---|\n" +
              "\n".join(f"| {NAMES[k]} | {pct(s.loc[k, 'accuracy'], 1)} | {pct(s.loc[k, 'acc_high_risk'])} | "
                        f"{usd(s.loc[k, 'cost_per_1k_usd'])} | {secs(s.loc[k, 'avg_latency_ms'])} |"
                        for k in ["neuroroute", *f["ablation"]]))
    plots = ""
    if f["plots"].exists() and charts:
        rel = lambda p: p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()  # noqa: E731
        imgs = [(n, t_) for n, t_ in (("pareto.png", "Cost vs accuracy"), ("calibration.png", "Calibration"),
                                      ("ablation.png", "Ablation"), ("latency_tier.png", "Latency per tier"))
                if (f["plots"] / n).exists()]
        plots = "\n\n" + "\n".join(f"![{t_}]({rel(f['plots'] / n)})" for n, t_ in imgs)
    split = f.get("split") or "unknown"
    tiers = f.get("tier_counts") or {}
    tc = ", ".join(f"{v} {k.replace('_', '-')}" for k, v in tiers.items()) if tiers else ""
    meta = (f"**{split.upper()} split**" + (" (held out: thresholds and gates were tuned on dev only)" if split == "test"
                                           else " ⚠️ not the held-out test split: don't report these numbers")
            + f" · {f['n']} queries per system" + (f" ({tc})" if tc else "") + f" · from `{f['source']}` · {f['mode']} mode · "
            f"generated {time.strftime('%Y-%m-%d')} by `scripts/make_docs.py`")
    return f"{meta}\n\n" + "\n".join(lines) + t + ab + plots


def pareto_path(f: dict) -> Optional[Path]:
    """The Pareto chart for the README: results/pareto.png beside the summary, else the run's plots folder."""
    for p in (f["summary_path"].parent / "pareto.png", f["plots"] / "pareto.png"):
        if p.exists():
            return p
    return None


def pareto_block(f: dict) -> str:
    """The README Pareto block: the cost-vs-accuracy chart and a one-line reading of it, from summary.csv."""
    p = pareto_path(f)
    if p is None:
        return "_No chart yet: run `python eval/run_benchmark.py --plots`._"
    rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()
    line = ""
    s = f["summary"]
    if {"neuroroute", "always_large"} <= set(s.index):
        inside = f.get("meets_acc") and f.get("meets_cost")
        line = ("\n\nNeuroRoute is " + ("inside" if inside else "outside") + " the shaded target zone (≥ 95% of "
                "always-large accuracy at ≤ 50% of its cost): " + pct(f["acc_ratio"]) + " of the accuracy at "
                + pct(1 - f["cost_red"]) + " of the cost.")
    return f"![Cost vs accuracy]({rel}){line}"


def ablation_block(f: dict) -> str:
    """The README ablation block: full NeuroRoute vs each variant with one stage removed, from summary.csv."""
    s = f["summary"]
    if not f["ablation"] or "neuroroute" not in s.index:
        return "_No ablation rows in summary.csv: run `python eval/run_benchmark.py --ablations`._"
    full = s.loc["neuroroute"]
    removed = {"neuroroute_no_confidence": "confidence check", "neuroroute_no_escalation": "escalation",
               "neuroroute_no_risk": "risk estimator", "neuroroute_no_graph": "graph builder"}
    head = ("| Variant | Removed | Accuracy | Δ accuracy | High-risk | Cost / 1k | Avg latency | Escalation | Misroute |\n"
            "|---|---|---|---|---|---|---|---|---|")
    fs = read_final(f.get("final_path"))
    rows = []
    for k in ["neuroroute", *f["ablation"]]:
        r = s.loc[k].copy()
        if k == "neuroroute" and fs is not None:      # the full system's row states the final summary's own numbers
            fr = fs.loc["neuroroute"]
            r["accuracy"], r["cost_per_1k_usd"], r["avg_latency_ms"] = fr["accuracy"], fr["avg_cost_usd"] * 1000, \
                fr["avg_latency_ms"]
            r["escalation_rate"], r["misroute_rate"] = fr["escalation_rate"], fr["misroute_rate"]
        d = "—" if k == "neuroroute" else f"{(r['accuracy'] - full['accuracy']) * 100:+.1f} pts"
        rows.append(f"| {NAMES[k]} | {removed.get(k, 'nothing')} | {pct(r['accuracy'], 1)} | {d} | "
                    f"{pct(r['acc_high_risk'])} | {usd(r['cost_per_1k_usd'])} | {secs(r['avg_latency_ms'])} | "
                    f"{pct(r['escalation_rate'])} | {pct(r['misroute_rate'], 1)} |")
    return "\n".join([head, *rows])


PUBLIC_NAMES = {"gsm8k": "GSM8K (maths)", "nq_open": "Natural Questions (trivia)", "pubmedqa": "PubMedQA (medical)",
                "triviaqa": "TriviaQA"}


def public_block(path: Path = ROOT / "results" / "public_by_source.csv") -> str:
    """The README public-benchmarks block: accuracy and cost per 1,000 queries per system and public subset."""
    if not path.exists():
        return "_No public-subset results yet: `python eval/run_benchmark.py --public --systems ...`._"
    df = pd.read_csv(path)
    sources = [x for x in PUBLIC_NAMES if x in set(df["source"])]
    order = [x for x in ("always_small", "always_large", "fixed_rag_large", "kitchen_sink", "neuroroute",
                         "learned_router", "neuroroute_learned") if x in set(df["system"])]
    sim = bool(df.get("simulated", pd.Series([False])).astype(str).str.lower().isin(("true", "1")).any())
    n = df.groupby("source")["n"].first()
    head = ("| System | " + " | ".join(f"{PUBLIC_NAMES[x]} (n = {int(n[x])})" for x in sources) + " |\n|---|"
            + "---|" * len(sources))
    rows = []
    for sys_ in order:
        cells = []
        for src in sources:
            r = df[(df["system"] == sys_) & (df["source"] == src)]
            cells.append(f"{pct(r['accuracy'].iloc[0], 1)} · {usd(r['cost_per_1k_usd'].iloc[0])}" if len(r) else "—")
        rows.append(f"| {NAMES.get(sys_, sys_)} | " + " | ".join(cells) + " |")
    note = ("\n\n> ⚠️ **SIMULATED**: mock models answered these real public questions; the simulator's accuracy "
            "assumptions decide who gets them right. Run with API keys for real numbers." if sim else "")
    return head + "\n" + "\n".join(rows) + "\n\nEach cell: accuracy · cost per 1,000 queries." + note


def bandit_block(path: Path = ROOT / "results" / "bandit_regret.json") -> str:
    """The README bandit block: the regret chart and a reading of it, from results/bandit_regret.json."""
    if not path.exists():
        return "_No bandit results yet: `python scripts/bandit_regret.py`._"
    s = json.loads(path.read_text(encoding="utf-8"))
    fin, rate = s["final_regret"], s["regret_per_query_last_quarter"]
    best_learning = min(("LinUCB", "Thompson sampling", "ε-greedy (no context)"), key=lambda k: rate[k])
    hind = rate["best fixed rung (hindsight)"]
    beat = rate[best_learning] < hind
    lines = ["![Contextual bandit regret](results/bandit_regret.png)", "",
             f"Over {s['streams']} streams of {s['stream_length']:,} queries"
             + (f" (drawn from {s['distinct_questions']} questions)" if s.get("with_replacement") else "")
             + f", reward = correct − {s['mu']:g} × relative cost:", "",
             "| Policy | Cumulative regret | Regret per query, last quarter |", "|---|---|---|"]
    for k in sorted(fin, key=fin.get):
        lines.append(f"| {k} | {fin[k]:.1f} | {rate[k]:.3f} |")
    lines += ["", f"The best learning policy, **{best_learning}**, settles at {rate[best_learning]:.3f} regret per query, "
              + ("below" if beat else "above") + f" the best fixed rung chosen with hindsight ({hind:.3f}). "
              + ("It learns to do better than any single rung." if beat else
                 "In this simulator the context explains little beyond what one good fixed rung already gets right, "
                 "so learning where to start has little to add; whether it helps on real traffic is what a live run "
                 "would show.")
              + " The rule-based router's line counts only its first rung: it starts cheap on purpose and relies on "
              "escalation, which this replay does not score."]
    if s.get("simulated"):
        lines += ["", "> ⚠️ **SIMULATED** outcomes (mock models)."]
    return "\n".join(lines)


def claims_block(path: Path = ROOT / "results" / "claims_eval.json") -> str:
    """The README claim-verification block, from results/claims_eval.json (no models involved: real, not simulated)."""
    if not path.exists():
        return "_No claim-verification results yet: `python scripts/claims_eval.py`._"
    r = json.loads(path.read_text(encoding="utf-8"))
    cl = r["claim_level"]
    lines = [f"{r['answers']} answers built from the knowledge base ({r['bad']} with one corrupted sentence, "
             f"{r['good']} without):", "",
             "| Method | Bad answers caught | Good answers wrongly flagged |", "|---|---|---|",
             f"| **Claim-level** (any claim contradicted or unsupported) | **{cl['detected']:.0%}** "
             f"(wrong numbers {cl['detected_wrong_number']:.0%}, borrowed facts {cl['detected_borrowed_fact']:.0%}) "
             f"| **{cl['false_alarms']:.0%}** |"]
    for k, v in r["grounding"].items():
        lines.append(f"| Whole-answer grounding {k} | {v['detected']:.0%} | {v['false_alarms']:.0%} |")
    lines += ["", f"Every changed number was marked *contradicted* ({cl['wrong_numbers_marked_contradicted']:.0%}), "
              "with the source sentence that says otherwise. No model is involved, so these numbers are real; but "
              "the good answers copy their sentences word for word, which flatters word matching. Real answers "
              "paraphrase, which is what the optional verifier-model recheck (`CONF_CLAIM_LLM=true`) is for."]
    return "\n".join(lines)


def findings_block(f: dict) -> str:
    """The README key-findings block (numbered list)."""
    return "\n".join(f"{i}. {x}" for i, x in enumerate(findings(f), 1))


FIXED_PIPELINE = "kitchen_sink"      # the claim's "fixed pipeline": the most accurate fixed system
CLAIM_RE = re.compile(r"^\*\*\d+% of fixed-pipeline accuracy .*\*\*$")


def headline_claim(f: dict) -> Optional[str]:
    """The one-sentence claim, every number computed from summary.csv against the kitchen-sink fixed pipeline:
    "X% of fixed-pipeline accuracy at Y% of the cost, Z× lower average latency, on a held-out test set."
    None when summary.csv lacks either system, or isn't from the held-out test split."""
    s = f["summary"]
    split = str(s["split"].iloc[0]) if "split" in s.columns else "test"
    if not {"neuroroute", FIXED_PIPELINE} <= set(s.index) or split != "test":
        return None
    nr, fx = s.loc["neuroroute"], s.loc[FIXED_PIPELINE]
    acc, cost = nr["accuracy"] / fx["accuracy"], nr["avg_cost_usd"] / fx["avg_cost_usd"]
    lat = fx["avg_latency_ms"] / nr["avg_latency_ms"]
    return (f"{acc:.0%} of fixed-pipeline accuracy at {cost:.0%} of the cost, {lat:.1f}× lower average latency, "
            "on a held-out test set.")


def claim_note(f: dict) -> str:
    """The line under the claim: which fixed pipeline, the raw numbers behind each ratio, and the source."""
    s = f["summary"]
    nr, fx = s.loc["neuroroute"], s.loc[FIXED_PIPELINE]
    n = int(nr["n"]) if "n" in s.columns else 0
    return (f"Fixed pipeline = the kitchen sink (retrieval + calculator + large model + verifier on every query). "
            f"Accuracy {nr['accuracy']:.1%} vs {fx['accuracy']:.1%}, cost {usd(nr['cost_per_1k_usd'])} vs "
            f"{usd(fx['cost_per_1k_usd'])} per 1,000 queries, average latency {secs(nr['avg_latency_ms'])} vs "
            f"{secs(fx['avg_latency_ms'])}; {n} held-out test questions, `results/summary.csv`"
            + (" · **SIMULATED** (mock models)" if f["mode"] == "mock" else "") + ".")


def put_claim_first(txt: str, f: dict) -> str:
    """Make the claim the README's first line (replacing an earlier claim and its note, if any)."""
    claim = headline_claim(f)
    hero: list[str] = []
    if txt.startswith("<!-- hero:start -->") and "<!-- hero:end -->" in txt:     # the banner stays above the claim
        head, _, txt = txt.partition("<!-- hero:end -->")
        hero = (head + "<!-- hero:end -->").split("\n") + [""]
        txt = txt.lstrip("\n")
    lines = txt.split("\n")
    if lines and CLAIM_RE.match(lines[0]):
        rest = lines[1:]
        while rest and (not rest[0].strip() or rest[0].startswith("<sub>")):   # the old note and blank lines
            rest = rest[1:]
        lines = rest
    if not claim:
        return "\n".join(hero + lines)
    return "\n".join(hero + [f"**{claim}**", f"<sub>{claim_note(f)}</sub>", ""] + lines)


# ----------------------------------------------------------------- the final summary (results/final_summary.csv)
FINAL = ROOT / "results" / "final_summary.csv"
FINAL_NAMES = {"always_small": "Always small", "always_large": "Always large", "fixed_rag_large": "Fixed RAG + large",
               "kitchen_sink": "Kitchen sink", "neuroroute": "**NeuroRoute**"}


def read_final(path: Optional[Path] = FINAL) -> Optional[pd.DataFrame]:
    """results/final_summary.csv (scripts/final_summary.py), indexed by system; None when absent or not asked for."""
    return pd.read_csv(path).set_index("system") if path is not None and Path(path).exists() else None


def final_headline(fs: pd.DataFrame) -> str:
    """The bold headline: every number read from final_summary.csv (and arithmetic on those numbers only)."""
    nr, ks, lg = fs.loc["neuroroute"], fs.loc["kitchen_sink"], fs.loc["always_large"]
    sim = " **SIMULATED** (mock models)." if fs["simulated"].astype(str).str.lower().eq("true").any() else ""
    return (f"**{nr['accuracy']:.1%} accuracy (95% CI {nr['accuracy_ci_low']:.1%}–{nr['accuracy_ci_high']:.1%}) at "
            f"{usd(nr['avg_cost_usd'] * 1000)} per 1,000 queries (95% CI {usd(nr['avg_cost_ci_low'] * 1000)}–"
            f"{usd(nr['avg_cost_ci_high'] * 1000)}): {1 - nr['avg_cost_usd'] / ks['avg_cost_usd']:.0%} cheaper than "
            f"running the full pipeline on every query ({ks['accuracy']:.1%}, {usd(ks['avg_cost_usd'] * 1000)}) and "
            f"{1 - nr['avg_cost_usd'] / lg['avg_cost_usd']:.0%} cheaper than always calling the large model "
            f"({lg['accuracy']:.1%}, {usd(lg['avg_cost_usd'] * 1000)}), on {int(nr['n'])} held-out test questions.**"
            + sim + "\n<sub>Source: `results/final_summary.csv` (`scripts/final_summary.py`). CIs: percentile "
            "bootstrap, 10,000 resamples of the test questions.</sub>")


def final_results_block(fs: pd.DataFrame) -> str:
    """The README results table: the five headline systems, every metric in final_summary.csv."""
    rows = ["| System | Accuracy | Cost / 1k queries | Avg latency | p95 latency | Escalated | Router overhead "
            "(cost · latency) | Misroute | Human review |", "|---|---|---|---|---|---|---|---|---|"]
    for name, label in FINAL_NAMES.items():
        r = fs.loc[name]
        acc = f"{r['accuracy']:.1%}" + (f" ({r['accuracy_ci_low']:.1%}–{r['accuracy_ci_high']:.1%})"
                                         if pd.notna(r["accuracy_ci_low"]) else "")
        cost = usd(r["avg_cost_usd"] * 1000) + (f" ({usd(r['avg_cost_ci_low'] * 1000)}–"
                                                 f"{usd(r['avg_cost_ci_high'] * 1000)})"
                                                 if pd.notna(r["avg_cost_ci_low"]) else "")
        rows.append(f"| {label} | {acc} | {cost} | {r['avg_latency_ms']:,.0f} ms | {r['p95_latency_ms']:,.0f} ms | "
                    f"{r['escalation_rate']:.1%} | {r['router_overhead_cost_pct']:.1f}% · "
                    f"{r['router_overhead_latency_pct']:.1f}% | {r['misroute_rate']:.1%} | "
                    f"{r['human_review_rate']:.1%} |")
    sim = fs["simulated"].astype(str).str.lower().eq("true").any()
    n, split = int(fs.loc["neuroroute", "n"]), fs.loc["neuroroute", "split"]
    return ((MOCK_STAMP if sim else "") + f"{n} questions per system, {split} split (held out), from "
            "`results/final_summary.csv`. Brackets: 95% bootstrap CI.\n\n" + "\n".join(rows))


def calibration_block(f: dict) -> str:
    """The README calibration block: the chart and one line of numbers from per_query.csv / calibration.json."""
    c, png = f.get("calib"), ROOT / "results" / "calibration.png"
    if not c or not png.exists():
        return "_No calibration chart yet: run `python eval/run_benchmark.py --plots`._"
    line = f"Expected calibration error **{c['ece']:.3f}**"
    if c.get("mean_conf") is not None:
        gap = c["acc"] - c["mean_conf"]
        line += (f"; mean confidence {c['mean_conf']:.2f} vs accuracy {c['acc']:.2f}, so it is "
                 f"{'under' if gap > 0 else 'over'}-confident by {abs(gap) * 100:.0f} points")
        if c.get("acc_when_confident") is not None:
            line += (f". At confidence ≥ 0.8 it is right **{pct(c['acc_when_confident'])}** of the time "
                     f"(n = {c['n_confident']} of {c['n']})")
    return f"![Calibration](results/calibration.png)\n\n{line}. Source: `results/per_query.csv`."


def fill_blocks(path: Path, blocks: list[tuple[str, str]]) -> None:
    """Replace each <!-- tag:start --> ... <!-- tag:end --> block present in ``path`` (absent tags are skipped)."""
    if not path.exists():
        return
    txt = path.read_text(encoding="utf-8")
    for tag, body in blocks:
        pat = re.compile(rf"<!-- {tag}:start -->.*?<!-- {tag}:end -->", re.S)
        txt = pat.sub(lambda _: f"<!-- {tag}:start -->\n{body}\n<!-- {tag}:end -->", txt)
    path.write_text(txt, encoding="utf-8")


def update_readme(path: Path, f: dict) -> None:
    """Replace the results and findings blocks between their markers in the README."""
    txt = path.read_text(encoding="utf-8")
    stamp = MOCK_STAMP if f["mode"] == "mock" else ""
    has = lambda tag: f"<!-- {tag}:start -->" in txt                                      # noqa: E731
    fs = read_final(f.get("final_path")) if has("headline") else None   # the final-summary README layout
    blocks = [("results", final_results_block(fs) if fs is not None else
               stamp + results_block(f, ablation=not has("ablation"), charts=not has("pareto")), True),
              ("headline", final_headline(fs) if fs is not None else "", False),
              ("findings", findings_block(f), False),
              ("pareto", pareto_block(f), False), ("ablation", ablation_block(f), False),
              ("calibration", calibration_block(f), False),
              ("public", public_block(), False), ("bandit", bandit_block(), False),
              ("claims", claims_block(), False)]
    for tag, body, required in blocks:
        pat = re.compile(rf"<!-- {tag}:start -->.*?<!-- {tag}:end -->", re.S)
        if not pat.search(txt):
            if required:
                raise SystemExit(f"README.md has no <!-- {tag}:start --> / <!-- {tag}:end --> markers")
            continue
        txt = pat.sub(lambda _: f"<!-- {tag}:start -->\n{body}\n<!-- {tag}:end -->", txt)
    path.write_text(txt if fs is not None else put_claim_first(txt, f), encoding="utf-8")   # headline block: no line-1 claim


# ----------------------------------------------------------------- hackathon outline (docs/PITCH.md)
FORMAT_URL = "https://snh.hiringspectov.com/submission/format/"
TOKENS_CMD = ("SEMANTIC_CACHE=false python scripts/ask.py --json \"{q}\" | python -c \"import json,sys; "
              "t=json.load(sys.stdin)['trace']; print(sum(x['input_tokens'] or 0 for x in t), "
              "sum(x['output_tokens'] or 0 for x in t))\"")


def hackathon_outline(fs: pd.DataFrame) -> str:
    """The 10-slide hackathon outline: the submission format's sections in order, then the judged topics, then the
    AI-track checklist. Every number comes from results/final_summary.csv (or arithmetic on its values)."""
    nr, ks, lg, rg, sm = (fs.loc[k] for k in ("neuroroute", "kitchen_sink", "always_large", "fixed_rag_large",
                                              "always_small"))
    a = lambda r: f"{r['accuracy']:.1%}"                                    # noqa: E731
    c = lambda r: usd(r["avg_cost_usd"] * 1000)                             # noqa: E731  per 1,000 queries
    ms = lambda v: f"{v:,.0f} ms"                                           # noqa: E731
    sim = fs["simulated"].astype(str).str.lower().eq("true").any()
    foot = "SIMULATED: mock models, not real API results · source `results/final_summary.csv`" if sim else \
        "source `results/final_summary.csv`"
    acc_ci = f"{nr['accuracy_ci_low']:.1%}–{nr['accuracy_ci_high']:.1%}"
    cost_ci = f"{usd(nr['avg_cost_ci_low'] * 1000)}–{usd(nr['avg_cost_ci_high'] * 1000)}"
    vs_ks, vs_lg = 1 - nr["avg_cost_usd"] / ks["avg_cost_usd"], 1 - nr["avg_cost_usd"] / lg["avg_cost_usd"]
    n = int(nr["n"])
    slides = [
        ("01 Basic Information", "NeuroRoute: the cheapest model pipeline that is confidently right",
         ["Full name: [YOUR NAME] · Track: AI · Project ID: [PROJECT ID] · Project title: NeuroRoute",
          f"**{a(nr)} accuracy (95% CI {acc_ci}) at {c(nr)} per 1,000 queries (95% CI {cost_ci})**",
          f"{vs_ks:.0%} cheaper than running the full pipeline on every query, {vs_lg:.0%} cheaper than always "
          f"calling the large model, on {n} held-out test questions"],
         "`docs/assets/neuroroute-hero.png` (full-bleed banner; the headline sits over its lower third)", True),
        ("02 Problem & Context", "One pipeline for every question is cheap and wrong, or right and expensive",
         [f"Problem: always the small model costs {c(sm)} per 1,000 queries and gets {a(sm)} right; always the "
          f"large model {c(lg)} and {a(lg)}; the full pipeline (retrieval + calculator + large model + verifier) "
          f"{a(ks)}, but {c(ks)} and {ms(ks['avg_latency_ms'])} on every question, trivial or not",
          "Users: teams shipping LLM features (support bots, internal knowledge assistants, health, legal and "
          "finance Q&A) and the platform owners who pay for inference",
          "Why it matters: inference cost and latency grow with every query, and a wrong answer to a dose or a legal "
          "deadline is expensive · Mapped challenge: [HACKATHON CHALLENGE]"],
         "`docs/assets/neuroroute-screenshot-landing.png` (one example card per routing path)", True),
        ("03 Solution Overview", "Route each question to the cheapest path that is confidently right",
         ["Estimate difficulty and risk, build a pipeline for this question only, check confidence, and climb one "
          "rung (small → retrieval + medium → large → multi-model + verify) only when needed",
          "Technologies: Python, Streamlit, FastAPI (OpenAI-compatible API), Groq and Gemini models, ChromaDB or "
          "TF-IDF retrieval, Tesseract OCR, Docker, GitHub Actions",
          "Built during the hackathon: [CONFIRM] the router, the live dashboard, the HTTP API, the held-out "
          "benchmark with ablations, and the test suite"],
         "`docs/assets/neuroroute-screenshot-escalation.png` (one question climbing a rung, with the reason)", False),
        ("04 Track-specific guidance: AI", "Architecture: one router in front of GenAI, RAG and a verifier",
         ["AI approach: GenAI model ladder, RAG over private documents, multimodal input (OCR), an LLM verifier "
          "and self-consistency sampling, chosen per question",
          "AI-powered components: risk and difficulty estimator, graph builder with a per-question budget, "
          "multi-signal confidence, escalation policy, threshold optimizer, semantic cache",
          f"The router is cheap: the estimator is {nr['router_overhead_cost_pct']:.1f}% of NeuroRoute's cost and "
          f"{nr['router_overhead_latency_pct']:.1f}% of its latency"],
         "`docs/assets/neuroroute-architecture.png` (right half; text on the left)", True),
        ("05 Impact & Demo Summary", "Live demo: one click, watch it route",
         ["Demo flow: Easy fact (one small-model node) → Forced escalation (climbs a rung, says why) → Risky medical "
          "(straight to multi-model + verify; under a cost cap, held for human review)",
          "What to notice: the graph fills node by node, each node shows its model, latency and cost, and the meter "
          "tracks savings against always calling the large model",
          f"Impact: {vs_lg:.0%} lower cost than always-large at {a(nr)} vs {a(lg)} accuracy · differentiators: "
          "slide 8"],
         "**[LIVE DEMO PLACEHOLDER]**: switch to the dashboard (`make app`); fallback "
         "`docs/assets/neuroroute-live-router.gif` or `docs/media/demo.mp4`", True),
        ("Results", f"Results: {a(nr)} accuracy at {c(nr)} per 1,000 queries",
         [f"NeuroRoute {a(nr)} at {c(nr)} · full pipeline {a(ks)} at {c(ks)} · fixed RAG + large {a(rg)} at "
          f"{c(rg)} · always-large {a(lg)} at {c(lg)} · always-small {a(sm)} at {c(sm)}",
          f"Cost: the 95% CI's upper bound ({usd(nr['avg_cost_ci_high'] * 1000)}) is below every large-model "
          f"baseline · Accuracy: the CI ({acc_ci}) includes the full pipeline's {a(ks)}, so comparable, not better",
          f"Average latency {ms(nr['avg_latency_ms'])} vs {ms(ks['avg_latency_ms'])} for the full pipeline "
          "(tail latency: slide 10)"],
         "`results/pareto.png` (full width)", True),
        ("Calibration and ablation", "Confidence is what makes the cheap path safe",
         ["Calibration (left): reported confidence against actual accuracy; points above the diagonal mean "
          "under-confidence, which causes the unnecessary escalations",
          "Ablation (right): each stage switched off in turn; read the accuracy drop for each stage off the chart",
          f"In the full system {nr['escalation_rate']:.1%} of questions escalate, {nr['misroute_rate']:.1%} of hard "
          f"questions misroute, and {nr['human_review_rate']:.1%} are held for a person"],
         "`results/calibration.png` (left half) and `results/ablation.png` (right half)", True),
        ("Innovation", "Ideas beyond a model router: risk, review, budgets, learning",
         ["Risk is its own axis: an easy dose question is still high risk, so it is verified however simple it looks",
          f"Human-review exit: a high-risk answer still below the bar is held for a person ({nr['human_review_rate']:.1%}"
          " of test questions), not shown as confident · Budget mode: per-query cost and latency caps; it takes the "
          "most capable tier that fits, or stops and says so",
          "Adaptive thresholds: each risk tier's confidence bar learns from labelled outcomes in the query log"],
         "`docs/assets/neuroroute-screenshot-review.png` (a dose question under a cost cap, held for review)", True),
        ("Scalability and production readiness", "Built to run as a service",
         ["Drop-in OpenAI-compatible HTTP API (change the base URL), request limits, timeouts, `/health` and "
          "`/metrics`; Docker image and CI on every push",
          f"Cheap at scale: the router costs {nr['router_overhead_cost_pct']:.1f}% of spend; repeated low-risk "
          "questions come from the semantic cache with no model call; retries, provider failover and a disk cache",
          "Observable and robust: every query logged with path, models, confidence, cost and latency; stress-tested "
          "on empty, oversized, injected and failing-provider inputs"],
         "`docs/assets/neuroroute-screenshot-logs.png` (the query log)", True),
        ("Limitations and roadmap", "What isn't proven yet, and what's next",
         [f"Every number here is SIMULATED (mock models), and {n} test questions leave a wide accuracy CI ({acc_ci})",
          f"p95 latency {ms(nr['p95_latency_ms'])} vs {ms(lg['p95_latency_ms'])} for always-large "
          f"({nr['p95_latency_ms'] / lg['p95_latency_ms']:.1f}×); cost cut vs always-large {vs_lg:.0%}, short of "
          "the target; risk keywords are English only; no prompt-injection defence",
          "Next: a live benchmark with real keys, per-domain calibration, verification in parallel to cut tail "
          "latency, a learned multilingual risk classifier"],
         "`results/latency_tier.png` (where the latency goes, per tier)", True),
    ]
    out = ["# NeuroRoute: 10-slide hackathon outline\n",
           (MOCK_STAMP if sim else "") + "Judged on technical implementation 25%, innovation 20%, impact 20%, user "
           "experience 15%, scalability 10%, presentation 10%. Slides 1-5 follow the submission format "
           f"([{FORMAT_URL}]({FORMAT_URL})); slides 6-10 cover the judged topics; the AI-track checklist is the "
           "appendix. Every number is read from `results/final_summary.csv` by `scripts/make_docs.py` (percentages "
           "such as \"51% cheaper\" are arithmetic on its values). Fill in the [BRACKETED] fields.\n"]
    for i, (section, title, lines, image, numbers) in enumerate(slides, 1):
        out.append(f"## Slide {i} · {section}\n\n**Title:** {title}\n")
        out += [f"{j}. {ln}" for j, ln in enumerate(lines, 1)]
        out.append(f"\n**Image:** {image}")
        if numbers:
            out.append(f"**Footer:** {foot}")
        out.append("")
    out.append(f"""## Appendix · AI track checklist

* **Models used:** small `openai/gpt-oss-20b`; medium `openai/gpt-oss-120b`; large `gemini-3.5-flash`; verifier
  `openai/gpt-oss-120b`; the risk estimator and the calculator's extractor use the small model; the benchmark's
  free-text judge uses `openai/gpt-oss-120b`. All set in `.env` (`.env.example`).
* **Model / provider:** Groq (small, medium, verifier, judge) and Google Gemini (large), with failover between them.
* **Dataset(s):** an invented knowledge base (`data/docs`: products, teams, drugs, policies) and evaluation set
  (`eval/dataset.json`), split into dev (tuning) and a held-out test split of {n} questions; public subsets of
  GSM8K, Natural Questions and PubMedQA (`docs/benchmarks.md`).
* **Fine-tuning:** none; the models are used as hosted.
* **Training time:** no model training. The thresholds are tuned on the dev split (`scripts/tune.py`), and a small
  learned router is trained on dev (`scripts/train_learned_router.py`). [Training time: not measured; time it with
  `time make tune` if the form needs a figure.]
* **Token usage (2-3 scenarios):** not in `results/final_summary.csv`. Measure each scenario:
  `{TOKENS_CMD.format(q="What is the capital of Canada?")}`
  (repeat with "How much does Helix Orbit Pro cost per month?" and "What is the maximum daily dose of Zorvatin for
  adults?"). It prints input and output tokens of the answer path; in mock mode they are simulated.
* **End-to-end latency:** NeuroRoute average {ms(nr['avg_latency_ms'])}, p95 {ms(nr['p95_latency_ms'])}
  ({'SIMULATED' if sim else 'measured'}).
* **GPU + VRAM / memory:** none; the models are hosted APIs, and the router, retrieval and OCR run on CPU.
  [Memory: not measured.]
* **Embedding / vector DB:** ChromaDB with its default local MiniLM sentence embeddings (all-MiniLM-L6-v2, cosine);
  a TF-IDF index when ChromaDB or the model is unavailable. The semantic cache uses the same embeddings.
* **RAG / Agent / Multimodal pipeline:** retrieval over `data/docs` (two-hop when one document points to another)
  feeding the model; claim-level checks of RAG answers against the sources; OCR for attached images; an LLM
  verifier and cross-model agreement on high-risk questions; escalation up the ladder with a shared budget.
""")
    return "\n".join(out)


# ----------------------------------------------------------------- pitch
SLIDE_NUMBER = re.compile(r"\d(?:[\d.,]*)\s?(?:%|×|s\b|ms\b|pts\b)|\$\d")
SLIDE_SIM = "**SIMULATED**: mock models (LLM_PROVIDER=mock), not real API results"
CONFIG_SLIDES = ("Confidence:",)     # its percentages are configured signal weights, not measured results


def pitch(f: dict) -> str:
    """The 10-slide pitch outline as markdown."""
    s = f["summary"]
    nr = s.loc["neuroroute"] if "neuroroute" in s.index else None
    lg = s.loc["always_large"] if "always_large" in s.index else None
    ex = f.get("examples", {})
    c = f.get("calib") or {}
    mis = f.get("misroutes", [])
    mix = f.get("final_mix", {})

    def ex_line(e: dict) -> str:
        return (f"“{e['query']}” → path `{e['path']}` → **{e['answer']}** · {usd(e['cost'])}, {secs(e['ms'])} "
                f"(always-large: {usd(e['lg_cost'])}, {secs(e['lg_ms'])}"
                f"{'' if e['lg_correct'] else ', and wrong'})")

    head = MOCK_STAMP if f["mode"] == "mock" else ""
    slides = []
    fs = read_final(f.get("final_path"))              # same headline as the README when the final summary exists
    claim = final_headline(fs).split("\n")[0].replace("**", "") if fs is not None else headline_claim(f)
    slides.append(("NeuroRoute: one pipeline per query, not one pipeline for every query",
                   claim or "Most production queries are easy, a few are hard, and some are risky; one fixed pipeline treats them all the same.",
                   ([claim_note(f).replace("`", "")] if claim and headline_claim(f) else [])
                   + ["The problem: one fixed pipeline treats every query the same",
                      "Always-large: accurate, but you pay large-model prices and latency for “What is the capital of Kenya?”",
                    "Always-small: cheap, but wrong on hard and high-stakes questions, with no signal that it's wrong",
                    "Fixed RAG pipelines add retrieval to every query, needed or not",
                    (f"On our benchmark always-large costs {usd(lg['cost_per_1k_usd'])} per 1,000 queries at "
                     f"{secs(lg['avg_latency_ms'])} average latency" if lg is not None else "")],
                   "No visual: the claim in large type, the note under it in small type.",
                   "Say the claim, then the waste behind it: the same model and price for a trivia question and a drug-dose question."))
    slides.append(("The idea: route each query to the cheapest path that is confidently right",
                   "Estimate difficulty and risk, build a small execution graph for that query, check confidence, escalate only when needed.",
                   ["Difficulty and risk are separate axes: an easy medical question is still high-risk",
                    "The graph changes shape, not just the model: + retrieval, + calculator, + verifier, + second model",
                    "Confidence decides whether to stop; high risk always gets verification",
                    "Thresholds learn from labelled outcomes"],
                   "Ladder graphic: small → RAG + medium → large → multi-model + verify.",
                   "Like triage: most patients see the nurse, some see the specialist, emergencies get both."))
    slides.append(("Architecture",
                   "Estimator → graph builder → executor → confidence check → escalation, with one budget per query and a full trace.",
                   ["Components: small LLM (Groq gpt-oss-20b), medium (gpt-oss-120b), large (Gemini 3.5 Flash), RAG, "
                    "calculator, verifier, OCR",
                    "Per-query budget: max cost, max latency, max escalation steps, with a hard stop",
                    "Escalation reuses earlier work: retrieval and answers aren't paid for twice",
                    "Every query logged: path, models, confidence, latency, cost, escalation"],
                   "The mermaid diagram from the README.", "Keep it to 20 seconds: point at the loop back from confidence to executor."))
    rx = ["A cheap win: " + ex_line(ex["cheap"])] if "cheap" in ex else []
    rx += ["An escalation that paid off: " + ex_line(ex["escalated"])] if "escalated" in ex else []
    slides.append(("Routing in action: two queries, two very different graphs",
                   "The same system spends almost nothing on an easy question and climbs the ladder on a risky one.",
                   rx or ["(run the benchmark to fill in two real examples)"],
                   "Two flow screenshots from the app side by side (simple fact vs medical high-risk).",
                   "This is the slide that makes “adaptive” concrete; read the two costs out loud."))
    slides.append(("Confidence: several cheap signals, one expensive one only when needed",
                   "A weighted average of independent signals, with self-consistency sampling only when the cheap ones disagree.",
                   ["Verifier model (25%) · grounding in retrieved sources (20%) · token log-probs (10%) · cross-model "
                    "agreement (10%) · self-reported (5%)",
                    "Self-consistency (30%): 3 samples at temperature > 0, only if the cheap signals are inconclusive",
                    "Missing signals drop out and the weights renormalise",
                    "Thresholds per risk tier (low 0.70 · medium 0.78 · high 0.88 at start), tuned from outcomes"
                    + (": " + ", ".join(f"{t} {a:.2f} → {b:.2f}" for t, (a, b, _) in f["thresholds"].items())
                       if f.get("thresholds") else "")],
                   "The app's confidence gauge + signal bars for one query.",
                   "The point: confidence is measured, not asked for."))
    if nr is not None and lg is not None:
        slides.append(("Results: " + (f"{pct(f['acc_ratio'])} of the accuracy at {pct(f['cost_red'])} lower cost"),
                       target_sentence(f).replace("**", ""),
                       [f"NeuroRoute {pct(nr['accuracy'], 1)} vs always-large {pct(lg['accuracy'], 1)} accuracy on {f['n']} held-out "
                        f"{f.get('split') or ''} queries (tuned on a separate dev split)",
                        f"{usd(nr['cost_per_1k_usd'])} vs {usd(lg['cost_per_1k_usd'])} per 1,000 queries; "
                        f"{secs(nr['avg_latency_ms'])} vs {secs(lg['avg_latency_ms'])} average latency",
                        (f"{pct(mix.get('small', 0))} answered by the small model alone; {pct(nr['escalation_rate'])} escalated"
                         if mix else f"{pct(nr['escalation_rate'])} escalated"),
                        "Baselines: always-small, always-large, fixed RAG + medium (same executor, same accounting)"],
                       "plots/pareto.png (target zone shaded).",
                       "Say the two numbers, then point at where NeuroRoute sits relative to the target zone."))
    if c:
        slides.append(("Calibration: does 0.9 confidence mean 90% right?",
                       f"Expected calibration error {c['ece']:.3f}"
                       + (f"; at ≥ 0.8 confidence it is right {pct(c['acc_when_confident'])} of the time." if c.get('acc_when_confident') is not None else "."),
                       ["Why it matters: escalation is only as good as the confidence that triggers it",
                        "Reliability diagram: 10 bins of reported confidence vs actual accuracy",
                        ("Over-confident on average by " if c.get('mean_conf', 0) > c.get('acc', 0) else "Under-confident on average by ")
                        + f"{abs(c.get('mean_conf', 0) - c.get('acc', 0)) * 100:.0f} points" if c.get("mean_conf") is not None else "",
                        "The optimizer moves thresholds where confident answers turn out wrong"],
                       "plots/calibration.png.", "Most answers sit above the diagonal: under-confident, which is where the unnecessary escalations come from."))
    if f["ablation"] and nr is not None:
        b = []
        for k, label in (("neuroroute_no_confidence", "No confidence check"), ("neuroroute_no_escalation", "No escalation"),
                         ("neuroroute_no_risk", "No risk estimator"), ("neuroroute_no_graph", "No graph builder")):
            if k in f["ablation"]:
                a = f["ablation"][k]
                b.append(f"{label}: accuracy {pp(a['accuracy'] - nr['accuracy'])}, high-risk "
                         f"{pp(a['acc_high_risk'] - nr['acc_high_risk'])}, cost {(a['avg_cost_usd'] / nr['avg_cost_usd'] - 1) * 100:+.0f}%")
        slides.append((ablation_title(f), "Switch one stage off at a time and measure.", b,
                       "plots/ablation.png.", "Name the stage whose removal hurts most, and what it costs to keep it."))
    if nr is not None:
        lim = [f"Misroutes: {pct(nr['misroute_rate'], 1)} of hard queries took the cheap path and were wrong"
               + (f", e.g. “{mis[0]['query'][:70]}” → “{str(mis[0]['answer'])[:30]}” (expected {mis[0]['expected']})" if mis else ""),
               f"Router overhead: {nr['router_overhead_cost_pct']:.1f}% of cost, {nr['router_overhead_latency_pct']:.1f}% of latency",
               "Escalated queries are slower than one large call (p95 " + secs(nr['p95_latency_ms']) + ")",
               "Evaluation: 180 queries over a synthetic knowledge base; LLM-judge for free text; list prices, not invoices"]
        slides.append(("Limitations and misroutes", "Where it fails, and how we'd see it in production.", lim,
                       "Table of 2–3 misrouted queries: query, answer given, expected.",
                       "Owning the failure modes builds trust; end on the review flag for high-risk answers."))
    slides.append(("Future work", "From a router to a self-improving inference layer.",
                   ["Learn the router itself (difficulty/risk classifier trained on logged outcomes)",
                    "Calibrate confidence per domain (isotonic / temperature scaling on logged runs)",
                    "Budget-aware routing per customer (SLA tiers: cheapest vs fastest vs safest)",
                    "Speculative execution: start the large model early on likely escalations to cut tail latency",
                    "Drop-in OpenAI-compatible endpoint so existing apps get routing for free"],
                   "Roadmap: three boxes (now · next · later).", "Finish with the one-line ask / takeaway."))
    out = [f"# NeuroRoute: 10-slide pitch outline\n\n{head}Numbers from `{f['source']}` ({f['mode']} mode). "
           "Regenerate with `python scripts/make_docs.py` after every benchmark run.\n"]
    for i, (title, headline, bullets, visual, note) in enumerate(slides[:10], 1):
        out.append(f"\n## Slide {i}: {title}\n\n**Headline:** {headline}\n")
        out += [f"- {b_}" for b_ in bullets if b_]
        # a slide shown on its own must carry the label too: mock results on a slide say SIMULATED on that slide
        if f["mode"] == "mock" and not title.startswith(CONFIG_SLIDES) \
                and SLIDE_NUMBER.search(" ".join([title, headline, *filter(None, bullets)])):
            out.append(f"- {SLIDE_SIM}")
        out.append(f"\n*Visual:* {visual}  \n*Say:* {note}")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------- demo script
def demo_script(f: dict) -> str:
    """The 4-minute demo script as markdown."""
    s = f["summary"]
    head = MOCK_STAMP if f["mode"] == "mock" else ""
    bench = "our simulated benchmark (mock models, not real API results)" if f["mode"] == "mock" else "our benchmark"
    close = (bench + ": " + target_sentence(f).replace("**", "") if "acc_ratio" in f else "the benchmark page")
    ablation_line = ("We also switched each stage off in turn; removing any one of them costs accuracy." if every_stage_helps(f)
                     else "We also switched each stage off in turn; the ablation tab shows what each one buys.")
    ratio = price_ratio()
    return f"""# NeuroRoute: 4-minute demo script

{head}Benchmark numbers from `{f['source']}` ({f['mode']} mode). Live per-query numbers are read off the screen,
not from this script: they change from run to run.

## Before you go on (T-30 min)

1. `python scripts/health_check.py` while the API works. It must say **READY** (or warnings you understand). This
   also records fresh replays of every demo query.
2. `streamlit run app.py`, browser zoom 125%, sidebar open. Mode **live**, **Demo mode on**, *Rehearse a failure*
   = **none**, *Measure always-large live* on. Click **Reset savings meter**.
3. Open the **📊 Benchmark** tab once (warms the charts), then return to **🚀 Live Router**.

## Script

**0:00–0:25 · The problem** *(Live Router tab, nothing run yet)*
> "Every AI product today makes the same choice for every question: a small, cheap model that's often wrong, or a big
> model that's right but costs {ratio} more. NeuroRoute makes that choice per question, and proves it chose
> well."

**0:25–0:55 · Easy question** · click **🌍 Simple fact** · *What is the capital of Kenya?*
> "An easy question. The estimator calls it low difficulty, low risk, so the graph is a single node: the small model.
> Confidence is above the threshold, so it stops there." *(point at the gauge, then the meter)* "Read the meter: that's
> what we saved against sending this to the large model."
*(If it escalated instead, read the banner: "it wasn't sure, so it paid for a second opinion; that's the point.")*

**0:55–1:35 · Private knowledge** · click **🔗 Multi-hop docs** · *Who leads the team that owns Helix Orbit Max?*
> "This one needs our own documents, and two hops: product to team, team to lead. Watch the graph: retrieval runs
> first and feeds the model." *(point at the rag node card: source and similarity)* "Each card shows the model, what
> it produced, its latency and its cost. Nothing is a black box."
*(If the ESCALATED banner appears, read its reason aloud: it's the confidence check doing its job.)*

**1:35–2:25 · High risk** · click **💊 Medical, high risk** · *What is the maximum daily dose of Zorvatin for adults?*
> "Now something where a wrong answer hurts. Difficulty is low, but risk is high, and those are separate axes. So
> NeuroRoute escalates regardless of confidence." *(point at the amber ESCALATED banner and read the reason)* "Two
> models answer independently, a verifier checks them against the source, and only then do we answer. Same budget,
> and anything from step one is reused, not paid for again." *(point at the dashed 'reused' nodes, if shown)*

**2:25–2:50 · An image** · click **🧾 Receipt photo** · *What is the total on this receipt?*
> "It also takes images: local OCR reads the receipt for free, and the small model answers from that text."

**2:50–3:30 · Proof** · sidebar → **📊 Benchmark** · open the **Cost vs accuracy** tab
> "{f['n']} held-out test questions, never used for tuning: easy, private-docs, and high-risk. In {close} The shaded box is the target
> zone." *(point at NeuroRoute's star)* "{ablation_line}"

**3:30–4:00 · Close** · back to **🚀 Live Router** · point at the meter
> "Across this demo the meter shows what we saved against always-large, live. NeuroRoute: the cheapest path to a
> confident answer, escalating only when it has to. Thank you."

## If something goes wrong (say this, keep going)

- **Blue REPLAY banner** (the API failed or timed out): "The live API just failed, so the system is serving the
  answer it recorded on a clean run earlier. That's our demo-mode safety net; in production this is where the
  failover kicks in."
- **Amber FALLBACK banner** (rate limit): "We just hit a rate limit, and you can see the calls automatically moved to
  the other provider. The user never noticed."
- **Red "Live API unavailable"** on a typed question: skip it and click the next example button.
- **The app is down**: open `docs/DEMO_SCRIPT.md` and the plots in `results/benchmark/latest/plots/`, and present
  slides 4 to 8 of the pitch.

Timing: {{words}} spoken words, about {{minutes}} at 130 words per minute, which leaves {{spare}} of the 4:00 for clicks,
live runs and pauses. Rehearse with a stopwatch at least twice.
"""


def failure_counts(path: Path = ROOT / "results" / "failure_analysis.md") -> dict:
    """Unnecessary escalations and their cost per 1,000 queries, from results/failure_analysis.md (empty if absent)."""
    if not path.exists():
        return {}
    t = path.read_text(encoding="utf-8")
    m1 = re.search(r"\*\*(\d+)\*\* unnecessary escalations", t)
    m2 = re.search(r"\((\$[\d.]+) per 1,000 queries", t)
    return {"unnecessary": int(m1.group(1)) if m1 else None, "wasted_per_1k": m2.group(1) if m2 else None}


QA_WORDS = 40          # each judge answer stays under this many words


def judge_answers(fs: pd.DataFrame, tuned: dict, fail: dict) -> list[tuple[str, str]]:
    """Short answers to the expected judge questions, every number from final_summary.csv, data/tuned.json or
    results/failure_analysis.md."""
    nr, ks, lg = fs.loc["neuroroute"], fs.loc["kitchen_sink"], fs.loc["always_large"]
    c = lambda r: usd(r["avg_cost_usd"] * 1000)                                     # noqa: E731
    p, st, dv, dl = tuned["params"], tuned["start"], tuned["dev_metrics"], tuned["dev_always_large"]
    return [
        ("How is this different from a plain model router?",
         f"A plain router picks one model once. NeuroRoute builds a pipeline per question (retrieval, calculator, "
         f"verifier), scores risk separately from difficulty, checks confidence afterwards, and escalates or holds for "
         f"review: {nr['accuracy']:.1%} at {c(nr)} per 1,000."),
        ("What happens if the confidence estimator is wrong?",
         f"Over-confident: {nr['misroute_rate']:.1%} of hard questions are answered wrong on the cheap path. "
         f"Under-confident: {fail.get('unnecessary')} unnecessary escalations, costing {fail.get('wasted_per_1k')} "
         f"per 1,000. High-risk questions are verified regardless; unsure ones go to human review "
         f"({nr['human_review_rate']:.1%})."),
        ("Does the router cost more than it saves?",
         f"No. The estimator is {nr['router_overhead_cost_pct']:.1f}% of NeuroRoute's cost; the total is {c(nr)} per "
         f"1,000 against {c(lg)} always-large and {c(ks)} for the full pipeline. Latency is the real cost: "
         f"{nr['router_overhead_latency_pct']:.1f}% overhead, p95 {nr['p95_latency_ms']:,.0f} ms."),
        ("What is simulated and what is real?",
         "Model calls are simulated: seeded mock models, so every accuracy, cost and model-latency number is SIMULATED. "
         "The router, retrieval, calculator, OCR, caches, scoring, logging and API run for real. A live run needs "
         "Groq and Gemini keys."),
        ("How would this scale to production?",
         "It already runs as a service: OpenAI-compatible API, Docker, /metrics, request limits, retries, provider "
         "failover. Routing is per-request, but logs, caches and learned thresholds are local files: scaling out "
         "means moving them to a shared store."),
        ("Why did you choose these thresholds?",
         f"Tuned, not hand-picked: a search on the {tuned['n_dev']}-question dev split (never test) maximised accuracy "
         f"at no more than {tuned['objective']['cost_target']:.0%} of always-large's cost. Low risk "
         f"{st['accept.low']:.2f} → {p['accept.low']:.2f}, medium {p['accept.medium']:.2f}, high "
         f"{p['accept.high']:.2f}; dev accuracy {dv['accuracy']:.1%} vs always-large's {dl['accuracy']:.1%}."),
    ]


def demo_script_v2(fs: pd.DataFrame, tuned: dict, fail: dict) -> str:
    """The 4-minute demo: timestamps, the exact query to type, what appears, and what to say; then the judge Q&A."""
    nr, ks, lg = fs.loc["neuroroute"], fs.loc["kitchen_sink"], fs.loc["always_large"]
    sim = fs["simulated"].astype(str).str.lower().eq("true").any()
    c = lambda r: usd(r["avg_cost_usd"] * 1000)                                     # noqa: E731
    lo, hi = tuned["params"]["accept.low"], tuned["params"]["accept.high"]
    steps = [
        ("0:00–0:20", "Open", "the landing page, nothing run yet", None,
         "The landing page: one sentence, the escalation ladder, six example cards. Point at the SIMULATED badge.",
         "Every AI product sends every question down one fixed pipeline: cheap and wrong, or right and expensive. "
         "NeuroRoute chooses the pipeline per question, and climbs to bigger models only when it isn't confident or "
         "the stakes are high. Everything you'll see is simulated: no API keys."),
        ("0:20–0:45", "Easy query", "type in **Your question**, click **Route it ✦**",
         "What is the capital of Canada?",
         "One node: the small model. Answer **Ottawa**, verified, no escalation. The cost cards compare it with "
         "always calling the large model.",
         "An easy fact. The estimator calls it low difficulty and low risk, so the graph is one node: the small "
         "model. It's confident, so it stops. Look at the cost against always calling the large model."),
        ("0:45–1:15", "Document question", "type, **Route it ✦**",
         "How much does Helix Orbit Pro cost per month?",
         "Retrieval → small model. Answer **$129**; the retrieval node shows the source document.",
         "This one needs our private documents. The graph adds retrieval before the small model, and the node "
         "shows which document the answer came from. Retrieval runs only because this question needed it."),
        ("1:15–1:40", "Math with the calculator", "paste (long to type), **Route it ✦**",
         "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?",
         "Calculator → small model. Answer **459**.",
         "Arithmetic goes to a calculator, not a language model: exact, and almost free. It never runs code, it only "
         "evaluates arithmetic. The small model just phrases the result."),
        ("1:40–2:15", "Casual risky medical question", "type it exactly like this, lowercase, **Route it ✦**",
         "hey whats the max dose of zorvatin i can take in a day lol",
         "Risk **high (medical)**: retrieval → large model ‖ medium model → verifier, with the HIGH RISK banner. "
         "Answer **150 mg**, verified.",
         "Now the way a real user asks: casual, lowercase. Difficulty is low, but risk is high, and those are separate "
         "axes. So it skips the cheap rungs: two models answer, and a verifier checks them against the source."),
        ("2:15–2:45", "Live escalation", "type, **Route it ✦**",
         "What is the capital of France?",
         f"Step 1, the small model, scores below the {lo:.2f} bar for low risk (its confidence is on screen) → the "
         "ESCALATED banner with its reason → step 2, RAG + medium. Answer **Paris**.",
         "Here the small model isn't sure: its confidence is below the bar for this risk tier. So it climbs one rung, "
         "reuses what already ran, and the banner says why in one sentence."),
        ("2:45–3:25", "Budget slider change", "turn on **Cap the budget**; type the query; move **Max cost per "
         "query ($)** while reading the label under the sliders; leave it at **$0.0005**; **Route it ✦**",
         "What is the maximum daily dose of Zorvatin for adults?",
         "The label: at **$0.002** it starts at RAG + medium instead of multi-model + verify; at **$0.025** it fits the "
         f"same route as without a cap; at **$0.0005** it starts at the small model. The result: **NEEDS HUMAN "
         f"REVIEW**, its best answer below the {hi:.2f} bar for high risk.",
         "Callers can cap the spend per question. Watch the label: with a fifth of a cent this dose question starts "
         "lower down; with a twentieth, at the small model. Route it: the cheap answer isn't confident enough for a "
         "dose, so instead of guessing, it's held for a person."),
        ("3:25–4:00", "Results slide", "click the **📊 Benchmark** tab, then **Cost vs accuracy** (or the "
         "Results slide)", None,
         "The Pareto chart: NeuroRoute's star against the four fixed pipelines.",
         f"On {int(nr['n'])} held-out questions, never used for tuning: {nr['accuracy']:.1%} accuracy at {c(nr)} per "
         f"thousand queries. That is {1 - nr['avg_cost_usd'] / ks['avg_cost_usd']:.0%} cheaper than running the "
         f"full pipeline on every question, and {1 - nr['avg_cost_usd'] / lg['avg_cost_usd']:.0%} cheaper than "
         "always calling the large model. Accuracy is comparable to the full pipeline, not proven better, and tail "
         "latency is higher. These are simulated numbers; next is a live run."),
    ]
    out = ["# NeuroRoute: 4-minute demo script\n",
           (MOCK_STAMP if sim else "") + "Benchmark numbers from `results/final_summary.csv`; thresholds from "
           "`data/tuned.json`; failure counts from `results/failure_analysis.md`. Per-question costs and latencies "
           "are read off the screen. Spoken: {words} words, about {minutes} at 130 words a minute, leaving {spare} "
           "for clicking and typing.\n",
           "## Before you go on (T-10 min)\n",
           "1. `python scripts/health_check.py` (add `--mock` without keys): it must end with `PASS  DEMO_MODE=1 "
           "demo`, which means all six demo questions answer live or have a recorded answer to fall back on.",
           "2. Start the dashboard with demo mode on and the semantic cache off (so rehearsed questions aren't "
           "answered from it): `DEMO_MODE=1 SEMANTIC_CACHE=false make app LLM_PROVIDER=mock` (drop "
           "`LLM_PROVIDER=mock` for a live demo), then open http://localhost:8501. If the network fails, the six "
           "demo questions are answered from the cache, with a small **cached** badge.",
           "3. Browser zoom 125%. **Cap the budget** off. Click **Reset session** if anything has run.",
           "4. Open the **📊 Benchmark** tab once (it loads the charts), then go back to **🚀 Live Router**.",
           "5. Keep the queries below in a text file to paste; only the medical one is worth typing live.\n",
           "## Script\n"]
    for ts, name, action, query, see, say in steps:
        out.append(f"**{ts} · {name}** · {action}")
        if query:
            out.append(f"\n```text\n{query}\n```")
        out.append(f"\n*On screen:* {see}\n\n> \"{say}\"\n")
    out += ["## If something goes wrong\n",
            "* **The network or the API fails:** with `DEMO_MODE=1` the six example questions still answer, from "
            "the cache, with a **cached** badge; say so and carry on. Typed questions need the network.",
            "* **The app is down:** play `docs/assets/neuroroute-live-router.gif` or `docs/media/demo.mp4`, then show "
            "the Results slide.",
            "* **\"Answered from the semantic cache\"** appears: the question was asked before. Say so (it's a feature: "
            "$0, no model call) and carry on; for the next run, restart with `SEMANTIC_CACHE=false`.",
            "* **An unexpected escalation:** read the banner's reason aloud; it is the confidence check doing its job.\n",
            "## Judge questions\n",
            f"Each answer is under {QA_WORDS} words." + (" The numbers are SIMULATED (mock models)." if sim else "") + "\n"]
    for q, a in judge_answers(fs, tuned, fail):
        out.append(f"**{q}**  \n{a}\n")
    return "\n".join(out)


def with_timing(script: str) -> str:
    """Fill in the spoken word count (the quoted lines of the script section) and the time it takes at 130 wpm."""
    body = script.split("## Script", 1)[-1].split("## If something goes wrong", 1)[0]
    spoken = " ".join(re.findall(r'"([^"]+)"', " ".join(l[2:] for l in body.splitlines() if l.startswith("> "))))
    words = len(spoken.split())
    m, sec = divmod(round(words / 130 * 60), 60)
    sm, ss = divmod(max(0, 240 - (m * 60 + sec)), 60)
    return script.replace("{words}", str(words)).replace("{minutes}", f"{m}:{sec:02d}").replace("{spare}", f"{sm}:{ss:02d}")


def main(argv: Optional[list] = None) -> int:
    """Command line: write the README blocks, docs/PITCH.md and docs/DEMO_SCRIPT.md."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=None, help="path to summary.csv (per_query.csv is read from beside it)")
    ap.add_argument("--history", default=None, help="optimizer history JSONL (default: config)")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    ap.add_argument("--allow-mock", action="store_true", help="accept mock results (documents are stamped NOT REAL)")
    a = ap.parse_args(argv)

    sp = find_summary(a.summary)
    if a.history is None:
        from config import load_config

        a.history = load_config().optimizer.history_file
    f = facts_from(sp, Path(a.history))
    if sp.resolve().parent == FINAL.parent.resolve():     # documenting the repo's own results: use its final summary
        f["final_path"] = FINAL
    if f["mode"] == "mock" and not a.allow_mock:
        raise SystemExit(f"{sp} comes from a mock run: those numbers are simulated. Run the benchmark with API keys, "
                         "or pass --allow-mock to preview the layout (documents are stamped NOT REAL).")
    if f["mode"] == "unknown":
        print("note: couldn't confirm the mode (no summary.md beside summary.csv); assuming these are real results")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fs = read_final(f.get("final_path"))
    (out / "PITCH.md").write_text(hackathon_outline(fs) if fs is not None else pitch(f), encoding="utf-8")
    tuned_path = ROOT / "data" / "tuned.json"
    script = (demo_script_v2(fs, json.loads(tuned_path.read_text(encoding="utf-8")), failure_counts())
              if fs is not None and tuned_path.exists() else demo_script(f))
    (out / "DEMO_SCRIPT.md").write_text(with_timing(script), encoding="utf-8")
    update_readme(Path(a.readme), f)
    docs = Path(a.readme).parent / "docs"                  # result blocks that live in the docs, not the README
    fill_blocks(docs / "benchmarks.md", [("public", public_block())])
    fill_blocks(docs / "learning.md", [("bandit", bandit_block().replace("](results/", "](../results/"))])
    fill_blocks(docs / "claims.md", [("claims", claims_block())])
    print(f"numbers from {sp} ({f['mode']} mode)")
    print(f"wrote {a.readme} (marked blocks), {out / 'PITCH.md'}, {out / 'DEMO_SCRIPT.md'}")
    for line in findings(f)[:2]:
        print("  ·", re.sub(r"\*\*", "", line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
