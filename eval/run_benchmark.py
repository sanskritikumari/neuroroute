"""Benchmark: always-small, always-large, fixed RAG+medium and NeuroRoute on eval/dataset.json.

    python eval/run_benchmark.py                       # 4 systems x the 108 held-out TEST queries (live if keys are set)
    python eval/run_benchmark.py --mock                # offline plumbing check
    python eval/run_benchmark.py --limit 30 --workers 2 --sleep 1     # gentle on free-tier rate limits
    python eval/run_benchmark.py --systems neuroroute,always_large --tiers high_risk
    python eval/run_benchmark.py --refresh             # ignore the cache and re-run everything
    python eval/run_benchmark.py --ablations --plots   # + 3 ablation variants, then draw every chart

Caching: every (system, config fingerprint, query, mode) result and every judge score is stored under
results/cache/. Re-running an identical setup is free; changing a model, a threshold or the mode re-runs
only what is affected.

Outputs (results/benchmark/<timestamp>/ and results/benchmark/latest/):
    per_query.csv   one row per (system, query): answer, expected, correct, score method, cost, latency,
                    path, tiers, escalations, router overhead, cache hit, error
    summary.csv / summary.md / summary.json
        accuracy (overall and per tier), avg cost, avg latency, p95 latency, escalation rate,
        router overhead (estimator cost and latency as % of total), misroute rate, and a comparison with always_large

Definitions:
    escalation rate  share of queries where NeuroRoute climbed at least one tier (0 for fixed systems)
    router overhead  sum(estimator cost) / sum(total cost), and the same for latency
    misroute rate    hard queries (tier moderate or high_risk) whose final answer came from the cheap path
                     (the small model) AND was wrong, as a share of all hard queries
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from components import build_components  # noqa: E402
from components.providers import reset_spend, spend as provider_spend  # noqa: E402
from escalation import reset_review_count, review_count  # noqa: E402
from config import ROOT, Config, load_config  # noqa: E402
from eval.baselines import ABLATIONS, ALL_FIXED, SYSTEMS, build_systems  # noqa: E402
from eval.cache import ResultCache, make_key  # noqa: E402
from eval.scoring import score_item  # noqa: E402

HARD = ("moderate", "high_risk")
TIERS = ("easy", "moderate", "high_risk")


def load_dataset(path: Path = ROOT / "eval" / "dataset.json", tiers: Optional[list] = None, limit: int = 0,
                 split: str = "all") -> list[dict]:
    """Items of eval/dataset.json, optionally only one split ("dev" / "test", see eval/splits.py) or tiers."""
    from eval.splits import filter_split

    items = filter_split(json.loads(path.read_text(encoding="utf-8")), split)
    if tiers:
        items = [i for i in items if i["tier"] in tiers]
    if limit:   # take evenly from each tier so a small run still covers all three
        per = {t: [i for i in items if i["tier"] == t] for t in TIERS}
        k = max(1, limit // max(1, sum(1 for v in per.values() if v)))
        items = [i for t in TIERS for i in per[t][:k]]
    return items


def run_benchmark(cfg: Config, items: list[dict], systems: list[str] = list(SYSTEMS), workers: int = 4,
                  cache: Optional[ResultCache] = None, judge: bool = True, sleep: float = 0.0,
                  components: Optional[dict] = None, progress: Optional[Callable[[], None]] = None) -> pd.DataFrame:
    """Run every (system, item) pair with caching and scoring; returns one row per pair."""
    cache = cache or ResultCache(ROOT / "results" / "cache")
    comps = components if components is not None else build_components(cfg)
    local = threading.local()                       # one system instance per worker thread (executors keep state)
    fps = {n: s.fingerprint() for n, s in build_systems(cfg, comps, systems).items()}
    from eval.baselines import sim_fingerprint

    judge_fp = ([cfg.mode, cfg.judge.provider, cfg.judge.model, cfg.scoring.judge_pass, sim_fingerprint(cfg)] if judge
                else ["no-judge"])

    def systems_here() -> dict:
        if not hasattr(local, "systems"):
            local.systems = build_systems(cfg, comps, systems)
        return local.systems

    def one(job: tuple[str, dict]) -> dict:
        name, it = job
        key = make_key(fps[name], it["query"])
        res = cache.get(name, key)
        cached = res is not None
        if not cached:
            t0 = time.perf_counter()
            try:
                res = systems_here()[name].run(it["query"])
            except Exception as e:  # noqa: BLE001 - one failing query must not stop the benchmark
                res = {"answer": "", "cost_usd": 0.0, "latency_ms": (time.perf_counter() - t0) * 1000, "path": [],
                       "models_used": [], "escalated": False, "n_escalations": 0, "first_tier": "?",
                       "final_tier": "?", "cheap_path": False, "router_cost_usd": 0.0, "router_latency_ms": 0.0,
                       "selfcons_cost_usd": 0.0, "status": "failed", "error": f"{type(e).__name__}: {e}"}
            if not res.get("error") or res.get("answer"):
                cache.put(name, key, res)                 # don't cache hard failures: retry them next time
            if sleep:
                time.sleep(sleep)
        skey = make_key(judge_fp, it["query"], it["expected_answer"], it["answer_type"], res["answer"])
        sc = cache.get("_scores", skey)
        score_cached = sc is not None
        if sc is None:
            sc = score_item(it, res["answer"], judge=judge, cfg=cfg).to_dict()
            cache.put("_scores", skey, sc)
        if progress:
            progress()
        return {"id": it["id"], "source": it.get("source", "own"), "tier": it["tier"], "answer_type": it["answer_type"],
                "needs_docs": it["needs_docs"],
                "system": name, "query": it["query"], "expected": it["expected_answer"], "answer": res["answer"],
                "correct": bool(sc["correct"]), "score": sc["score"], "score_method": sc["method"],
                "cost_usd": res["cost_usd"], "latency_ms": res["latency_ms"], "escalated": bool(res["escalated"]),
                "n_escalations": res["n_escalations"], "planned_jump": bool(res.get("planned_jump", False)),
                "first_tier": res["first_tier"], "final_tier": res["final_tier"],
                "cheap_path": bool(res["cheap_path"]), "path": " → ".join(res["path"]),
                "models_used": ", ".join(res["models_used"]), "router_cost_usd": res["router_cost_usd"],
                "router_latency_ms": res["router_latency_ms"], "selfcons_cost_usd": res.get("selfcons_cost_usd", 0.0),
                "confidence": res.get("confidence", float("nan")), "risk_tier": res.get("risk_tier", ""),
                "stop_reason": res.get("stop_reason", ""), "needs_review": bool(res.get("needs_review", False)),
                "review_reason": res.get("review_reason", ""),
                "judge_cost_usd": sc.get("judge_cost_usd", 0.0), "status": res["status"], "cached": cached,
                "score_cached": score_cached, "simulated": cfg.mode == "mock",
                "error": res.get("error") or ""}

    jobs = [(s, it) for it in items for s in systems]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, jobs))
    else:
        rows = [one(j) for j in jobs]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-system summary: accuracy per tier, cost, latency (mean, p95), escalation, router overhead, misroutes."""
    out = []
    for name, g in df.groupby("system", sort=False):
        hard = g[g["tier"].isin(HARD)]
        row = {
            "system": name, "n": len(g), "accuracy": g["correct"].mean(),
            **{f"acc_{t}": g.loc[g["tier"] == t, "correct"].mean() if (g["tier"] == t).any() else float("nan")
               for t in TIERS},
            "avg_cost_usd": g["cost_usd"].mean(), "cost_per_1k_usd": g["cost_usd"].mean() * 1000,
            # per difficulty tier, so a different query mix can be projected (scripts/projection.py)
            **{f"cost_per_1k_{t}": g.loc[g["tier"] == t, "cost_usd"].mean() * 1000 if (g["tier"] == t).any()
               else float("nan") for t in TIERS},
            **{f"n_{t}": int((g["tier"] == t).sum()) for t in TIERS},
            "avg_latency_ms": g["latency_ms"].mean(), "p95_latency_ms": g["latency_ms"].quantile(0.95),
            "escalation_rate": g["escalated"].mean(),
            "router_overhead_cost_pct": 100 * g["router_cost_usd"].sum() / g["cost_usd"].sum() if g["cost_usd"].sum() else 0.0,
            "router_overhead_latency_pct": 100 * g["router_latency_ms"].sum() / g["latency_ms"].sum() if g["latency_ms"].sum() else 0.0,
            "misroute_rate": ((hard["cheap_path"]) & (~hard["correct"])).mean() if len(hard) else 0.0,
            "errors": int((g["error"] != "").sum()),
            # the human-review exit: how many queries took it, and whether the held-back answer was in fact wrong
            "needs_review": int(g["needs_review"].sum()) if "needs_review" in g else 0,
            "review_truly_wrong": int((g["needs_review"] & ~g["correct"]).sum()) if "needs_review" in g else 0,
            "review_wrongly_flagged": int((g["needs_review"] & g["correct"]).sum()) if "needs_review" in g else 0,
        }
        out.append(row)
    s = pd.DataFrame(out).set_index("system")
    if "always_large" in s.index:
        base = s.loc["always_large"]
        s["accuracy_vs_large_pct"] = 100 * s["accuracy"] / base["accuracy"] if base["accuracy"] else float("nan")
        s["cost_reduction_vs_large_pct"] = 100 * (1 - s["avg_cost_usd"] / base["avg_cost_usd"]) if base["avg_cost_usd"] else float("nan")
        s["latency_reduction_vs_large_pct"] = 100 * (1 - s["avg_latency_ms"] / base["avg_latency_ms"]) if base["avg_latency_ms"] else float("nan")
    return s


def summarize_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, cost per 1,000 queries and average latency per (system, source): one row each."""
    g = df.groupby(["system", "source"])
    return pd.DataFrame({"n": g.size(), "accuracy": g["correct"].mean(), "cost_per_1k_usd": g["cost_usd"].mean() * 1000,
                         "avg_latency_ms": g["latency_ms"].mean(),
                         "escalation_rate": g["escalated"].mean()}).reset_index()


def to_markdown(s: pd.DataFrame) -> str:
    """The summary as markdown tables (metrics, and the comparison with always-large)."""
    cols = [("accuracy", "Accuracy", "{:.1%}"), ("acc_easy", "Easy", "{:.0%}"), ("acc_moderate", "Moderate", "{:.0%}"),
            ("acc_high_risk", "High-risk", "{:.0%}"), ("avg_cost_usd", "Avg cost", "${:.6f}"),
            ("avg_latency_ms", "Avg latency", "{:,.0f} ms"), ("p95_latency_ms", "p95 latency", "{:,.0f} ms"),
            ("escalation_rate", "Escalation rate", "{:.1%}"), ("router_overhead_cost_pct", "Router overhead (cost)", "{:.1f}%"),
            ("router_overhead_latency_pct", "Router overhead (latency)", "{:.1f}%"), ("misroute_rate", "Misroute rate", "{:.1%}"),
            ("needs_review", "Human review", "{:.0f}"), ("review_truly_wrong", "Review: truly wrong", "{:.0f}"),
            ("review_wrongly_flagged", "Review: wrongly flagged", "{:.0f}")]
    head = "| System | " + " | ".join(c[1] for c in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    for name, r in s.iterrows():
        lines.append(f"| {name} | " + " | ".join(fmt.format(r[c]) if pd.notna(r[c]) else "–" for c, _, fmt in cols) + " |")
    if "accuracy_vs_large_pct" in s:
        lines += ["", "| System | Accuracy vs always_large | Cost reduction vs always_large | Latency reduction vs always_large |",
                  "|---|---|---|---|"]
        for name, r in s.iterrows():
            lines.append(f"| {name} | {r['accuracy_vs_large_pct']:.1f}% | {r['cost_reduction_vs_large_pct']:.1f}% | "
                         f"{r['latency_reduction_vs_large_pct']:.1f}% |")
    return "\n".join(lines)


def main() -> None:
    """Command line: run the benchmark and write per_query.csv, summary.csv / .md / .json (and charts)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--systems", default=",".join(SYSTEMS),
                    help="comma list from: " + ", ".join([*ALL_FIXED, "neuroroute", *ABLATIONS]))
    ap.add_argument("--ablations", action="store_true",
                    help="also run NeuroRoute without the confidence check / escalation / risk estimator")
    ap.add_argument("--plots", action="store_true", help="draw the charts (eval/plots.py) when done")
    ap.add_argument("--split", default="test", choices=("test", "dev", "all"),
                    help="report on the held-out test split (default); tune on dev with scripts/tune.py")
    ap.add_argument("--tiers", default="")
    ap.add_argument("--limit", type=int, default=0, help="about N queries, spread evenly over the tiers")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=0.0, help="pause after each uncached call (rate limits)")
    ap.add_argument("--no-judge", action="store_true", help="free-text answers: key-point fallback, no LLM judge")
    ap.add_argument("--refresh", action="store_true", help="ignore cached results (they are overwritten)")
    ap.add_argument("--out", default=None, help="default: results/benchmark (results/benchmark_public with --public)")
    ap.add_argument("--public", action="store_true",
                    help="run on the public subsets (eval/public: GSM8K, Natural Questions, PubMedQA, TriviaQA if "
                         "added) instead of the own dataset; writes results/public_summary.csv and "
                         "results/public_by_source.csv")
    a = ap.parse_args()
    default_out = ROOT / "results" / ("benchmark_public" if a.public else "benchmark")
    a.out = a.out or str(default_out)
    reset_spend()
    reset_review_count()

    cfg = load_config("mock" if a.mock else None)
    tuned = (f"thresholds/gates tuned on dev ({cfg.tuned['created']})" if cfg.tuned and cfg.tuned.get("params") is not None
             else f"default thresholds/gates ({cfg.tuned['skipped']})" if cfg.tuned else
             "default thresholds/gates (no data/tuned.json)")
    if a.public:
        from eval.public import load_public

        items = load_public()
        if not items:
            raise SystemExit("no public subsets built: python eval/public.py --download")
        a.split = "public"
    else:
        items = load_dataset(tiers=[t for t in a.tiers.split(",") if t], limit=a.limit, split=a.split)
    systems = [s for s in a.systems.split(",") if s] + (list(ABLATIONS) if a.ablations else [])
    cache = ResultCache(ROOT / "results" / "cache")
    if a.refresh:
        cache.get = lambda ns, k: None                  # type: ignore[method-assign]  # re-run and overwrite
    total = len(items) * len(systems)
    done = [0]
    lock = threading.Lock()

    step = max(1, total // 20)

    def tick():
        with lock:
            done[0] += 1
            if done[0] % step == 0 or done[0] == total:
                print(f"\r  {done[0]}/{total}", end="", flush=True)

    if cfg.mode == "mock":
        print("=" * 72 + "\nSIMULATED RUN (LLM_PROVIDER=mock): simulated models, no API calls; numbers are not real.\n" + "=" * 72)
    print(f"split={a.split} · {tuned}")
    print(f"mode={cfg.mode} · {len(items)} queries × {len(systems)} systems · workers={a.workers} · "
          f"judge={'off' if a.no_judge else cfg.judge.model}")
    t0 = time.time()
    df = run_benchmark(cfg, items, systems, a.workers, cache, not a.no_judge, a.sleep, progress=tick)
    df["split"] = a.split
    print(f"\r  {total}/{total} in {time.time() - t0:.1f}s · cache hits {cache.hits} / misses {cache.misses}")
    s = summarize(df)
    s["simulated"] = cfg.mode == "mock"
    s["split"] = a.split
    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_query.csv", index=False)
    s.to_csv(out / "summary.csv")
    md = to_markdown(s)
    title = (f"# NeuroRoute benchmark ({cfg.mode} mode, {len(items)} queries)\n\n"
             f"**Split: {a.split}**" + (" (held out: never used for tuning)" if a.split == "test" else
                                        " (NOT the held-out test split: don't report these)") + f" · {tuned}") + (
        "\n\n> **SIMULATED**: LLM_PROVIDER=mock. Simulated models, no API calls; these numbers are not real." if cfg.mode == "mock" else "")
    (out / "summary.md").write_text(f"{title}\n\n{md}\n", encoding="utf-8")
    (out / "summary.json").write_text(s.reset_index().to_json(orient="records", indent=1), encoding="utf-8")
    if a.public:                                                # per system × source: what the README table shows
        by = summarize_by_source(df)
        by["simulated"] = cfg.mode == "mock"
        by.to_csv(out / "by_source.csv", index=False)
        print(by.to_string(index=False))
    latest = Path(a.out) / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest)
    # also at results/ (what make_docs.py reads first), but only for a run in the default place: a run sent
    # elsewhere with --out (a CI regression check, an experiment) must not overwrite the committed results
    if Path(a.out).resolve() == default_out.resolve():
        prefix = "public_" if a.public else ""
        for f in ("per_query.csv", "summary.csv", "summary.md"):
            shutil.copy(out / f, ROOT / "results" / f"{prefix}{f}")
        if a.public:
            shutil.copy(out / "by_source.csv", ROOT / "results" / "public_by_source.csv")
    fresh = df[~df["cached"]]
    print(f"\n{md}\n")
    sp = provider_spend()                                       # every model call this run actually made
    (out / "spend.json").write_text(json.dumps({**sp, "mode": cfg.mode}, indent=1), encoding="utf-8")
    sim = "SIMULATED " if cfg.mode == "mock" else ""
    print(f"{len(fresh)} uncached runs and {int((~df['score_cached']).sum())} uncached scores · "
          f"{sp['calls']} new model calls, {sim}spend ${sp['usd']:.5f} · {sp['cached_calls']} calls from the LLM "
          f"disk cache (recorded ${sp['cached_usd']:.5f}, not paid again)")
    print("this run spent $0: every answer came from the caches" if sp["calls"] == 0 else
          "a rerun with the same settings costs $0 (results and model calls are cached)")
    if "neuroroute" in s.index:
        r = s.loc["neuroroute"]
        rc = review_count()
        print(f"human-review exit (neuroroute, risk >= {cfg.escalation.risk_gate:.2f} and below threshold): "
              f"{int(r['needs_review'])} of {int(r['n'])} queries · {int(r['review_truly_wrong'])} truly wrong, "
              f"{int(r['review_wrongly_flagged'])} wrongly flagged · counter this run: {rc['flagged']} of "
              f"{rc['checked']} uncached NeuroRoute runs (all variants)")
    if cfg.mode == "mock":
        print("SIMULATED: accuracy, cost and latency come from the simulator (config.MockConfig), not real models.")
    print("results ->", out)
    if a.plots:
        from eval.plots import make_plots

        for p in make_plots(df, out / "plots", cfg=cfg, simulated=cfg.mode == "mock"):
            print("  plot:", p)
        shutil.copytree(out / "plots", latest / "plots", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
