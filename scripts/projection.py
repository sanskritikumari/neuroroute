"""Cost per 1,000 queries per system, and projected monthly savings of NeuroRoute, for an assumed query mix.

    python scripts/projection.py                                   # the mix in QUERY_MIX below
    python scripts/projection.py --mix easy=0.7,moderate=0.2,high_risk=0.1
    python scripts/projection.py --volumes 50000,2000000           # other monthly volumes

Reads results/summary.csv (eval/run_benchmark.py), which has each system's average cost per query for each
difficulty tier of the benchmark (cost_per_1k_easy / _moderate / _high_risk). Your traffic will not have the
benchmark's mix (a third of each), so the cost per 1,000 queries is re-weighted to QUERY_MIX:

    cost per 1k (mix) = Σ_tier  share_tier × cost per 1k_tier

and the monthly saving of NeuroRoute against a baseline at a monthly volume V is

    saving per month = V / 1,000 × (baseline cost per 1k − NeuroRoute cost per 1k)

Every line of that arithmetic is printed. Accuracy is re-weighted the same way, so a saving is never shown without
what it costs in accuracy. Model prices are the per-token prices in config.py; when summary.csv comes from a mock
run, every figure is SIMULATED and says so.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# ---- the one assumption to change: share of each difficulty tier in your traffic (must add up to 1) ----------
QUERY_MIX = {"easy": 0.50, "moderate": 0.30, "high_risk": 0.20}

VOLUMES = [100_000, 1_000_000, 10_000_000]          # queries per month
BASELINES = ["always_large", "kitchen_sink"]          # NeuroRoute is compared against these
TIERS = ("easy", "moderate", "high_risk")
SHORT = {"always_large": "always-large", "kitchen_sink": "the kitchen sink"}
LABELS = {"always_small": "Always small", "always_large": "Always large", "fixed_rag_large": "Fixed RAG + large",
          "kitchen_sink": "Kitchen sink (everything, every query)", "neuroroute": "NeuroRoute"}


def usd(x: float) -> str:
    """Dollars with sensible precision: cents above $100, more digits for small amounts."""
    if abs(x) >= 100:
        return f"${x:,.0f}"
    if abs(x) >= 1:
        return f"${x:,.2f}"
    return f"${x:,.4f}"


def per_1k(x: float) -> str:
    """A cost per 1,000 queries, always to 4 decimals, so every printed line of arithmetic reproduces exactly."""
    return f"${x:,.4f}"


def break_even_high_risk(summary: pd.DataFrame, mix: dict, baseline: str) -> Optional[float]:
    """High-risk share at which NeuroRoute costs the same as ``baseline``, keeping easy : moderate as in ``mix``.
    None when NeuroRoute is cheaper at every share (or dearer at every share)."""
    em = mix["easy"] + mix["moderate"]
    we, wm = (mix["easy"] / em, mix["moderate"] / em) if em else (0.5, 0.5)
    n, b = summary.loc["neuroroute"], summary.loc[baseline]
    gain = (we * b["cost_per_1k_easy"] + wm * b["cost_per_1k_moderate"]) - (we * n["cost_per_1k_easy"] + wm * n["cost_per_1k_moderate"])
    loss = n["cost_per_1k_high_risk"] - b["cost_per_1k_high_risk"]
    if gain <= 0 or loss <= 0:
        return None
    return gain / (gain + loss)


def parse_mix(text: str) -> dict:
    """'easy=0.5,moderate=0.3,high_risk=0.2' -> {tier: share}."""
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def check_mix(mix: dict) -> None:
    """Every tier present, shares between 0 and 1, adding up to 1."""
    if set(mix) != set(TIERS):
        raise ValueError(f"the mix needs exactly these tiers: {', '.join(TIERS)} (got {', '.join(mix)})")
    if any(not 0 <= v <= 1 for v in mix.values()) or not math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"shares must be between 0 and 1 and add up to 1 (they add up to {sum(mix.values()):.3f})")


def weighted(row: pd.Series, mix: dict, prefix: str) -> float:
    """Σ share × value over the tiers, for columns ``<prefix><tier>``."""
    return sum(mix[t] * row[f"{prefix}{t}"] for t in TIERS)


def arithmetic(row: pd.Series, mix: dict, prefix: str, fmt: Callable[[float], str]) -> str:
    """The weighted sum written out: '0.50 × $0.28 + 0.30 × $0.19 + 0.20 × $3.53'."""
    return " + ".join(f"{mix[t]:.2f} × {fmt(row[f'{prefix}{t}'])}" for t in TIERS)


def project(summary: pd.DataFrame, mix: dict, volumes: list) -> dict:
    """Mix-weighted cost and accuracy per system, and NeuroRoute's monthly saving vs each baseline at each volume."""
    check_mix(mix)
    need = [f"cost_per_1k_{t}" for t in TIERS] + [f"acc_{t}" for t in TIERS]
    missing = [c for c in need if c not in summary.columns]
    if missing:
        raise ValueError(f"summary.csv lacks {', '.join(missing)}: rerun python eval/run_benchmark.py")
    systems = [s for s in LABELS if s in summary.index]
    cost = {s: weighted(summary.loc[s], mix, "cost_per_1k_") for s in systems}
    acc = {s: weighted(summary.loc[s], mix, "acc_") for s in systems}
    savings = {b: {v: v / 1000 * (cost[b] - cost["neuroroute"]) for v in volumes}
               for b in BASELINES if b in cost and "neuroroute" in cost}
    return {"systems": systems, "cost": cost, "acc": acc, "savings": savings}


def report(summary: pd.DataFrame, mix: dict, volumes: list) -> str:
    """The whole printout: assumption, per-tier costs, the weighting, then the savings with their arithmetic."""
    p = project(summary, mix, volumes)
    simulated = bool(summary.get("simulated", pd.Series([False])).any())
    split = summary["split"].iloc[0] if "split" in summary.columns else "?"
    n = int(summary.loc["neuroroute", "n"]) if "n" in summary.columns and "neuroroute" in summary.index else 0
    L = []
    if simulated:
        L += ["SIMULATED: summary.csv comes from a mock run (simulated models). These are not real costs.", ""]
    L += [f"Source: results/summary.csv · {split} split, {n} questions per system",
          "Query mix assumed (QUERY_MIX in scripts/projection.py, or --mix): "
          + ", ".join(f"{t.replace('_', '-')} {mix[t]:.0%}" for t in TIERS), ""]

    # 1. measured cost per tier
    L.append("1. Measured cost per 1,000 queries, by difficulty tier")
    w = max(len(LABELS[s]) for s in p["systems"])
    L.append(f"   {'System':<{w}}  {'Easy':>9}  {'Moderate':>9}  {'High-risk':>9}  {'Benchmark mix':>13}")
    for s in p["systems"]:
        r = summary.loc[s]
        L.append(f"   {LABELS[s]:<{w}}  " + "  ".join(f"{usd(r[f'cost_per_1k_{t}']):>9}" for t in TIERS)
                 + f"  {usd(r['cost_per_1k_usd']):>13}")
    L.append("   (benchmark mix = the test split's own mix, a third of each tier)")
    L.append("")

    # 2. re-weighted to the assumed mix
    L.append("2. Cost per 1,000 queries at the assumed mix = Σ share × tier cost")
    for s in p["systems"]:
        r = summary.loc[s]
        L.append(f"   {LABELS[s]:<{w}}  {arithmetic(r, mix, 'cost_per_1k_', per_1k)} = {per_1k(p['cost'][s])}")
    L.append("")
    L.append("   Accuracy at the same mix (what the saving buys or gives up):")
    for s in p["systems"]:
        r = summary.loc[s]
        L.append(f"   {LABELS[s]:<{w}}  {arithmetic(r, mix, 'acc_', lambda v: f'{v:.1%}')} = {p['acc'][s]:.1%}")
    L.append("")

    # 3. monthly savings
    nr = p["cost"]["neuroroute"]
    L.append("3. Projected monthly savings of NeuroRoute = volume / 1,000 × (baseline − NeuroRoute) per 1k")
    for b, by_v in p["savings"].items():
        diff = p["cost"][b] - nr
        dacc = p["acc"]["neuroroute"] - p["acc"][b]
        L.append(f"   vs {LABELS[b]}: {per_1k(p['cost'][b])} − {per_1k(nr)} = {per_1k(diff)} per 1,000 queries "
                 f"({diff / p['cost'][b]:.1%} {'cheaper' if diff >= 0 else 'MORE expensive'}); accuracy "
                 f"{p['acc']['neuroroute']:.1%} vs {p['acc'][b]:.1%} ({dacc * 100:+.1f} pts)")
        for v, sav in by_v.items():
            L.append(f"     {v:>12,} queries/month: {v:,} / 1,000 × {per_1k(diff)} = {usd(sav)} per month "
                     f"({usd(sav * 12)} per year)")
        L.append("")

    # what the mix does: where NeuroRoute stops saving
    hr = summary.loc["neuroroute", "cost_per_1k_high_risk"]
    dearer = [b for b in p["savings"] if hr > summary.loc[b, "cost_per_1k_high_risk"]]
    if dearer:
        L.append(f"Sensitivity: on high-risk queries NeuroRoute costs {per_1k(hr)} per 1k, more than "
                 + " and ".join(f"{SHORT.get(b, b)} ({per_1k(summary.loc[b, 'cost_per_1k_high_risk'])})" for b in dearer)
                 + ",\nbecause it always runs two models and a verifier there. So the saving shrinks as the high-risk "
                   "share grows.\nBreak-even high-risk share (the rest split easy : moderate in the same ratio as "
                 + f"the mix, {mix['easy']:.2f} : {mix['moderate']:.2f}):")
        for b in dearer:
            be = break_even_high_risk(summary, mix, b)
            if be is not None:
                L.append(f"   vs {SHORT.get(b, b)}: NeuroRoute stops saving money above {be:.0%} high-risk traffic")
    return "\n".join(L)


def main(argv: Optional[list] = None) -> int:
    """Command line: print the projection."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary.csv"))
    ap.add_argument("--mix", default=None, help="e.g. easy=0.5,moderate=0.3,high_risk=0.2 (default: QUERY_MIX)")
    ap.add_argument("--volumes", default=None, help="monthly query volumes, comma-separated (default: 100k,1M,10M)")
    a = ap.parse_args(argv)
    path = Path(a.summary)
    if not path.exists():
        print(f"{path} not found: run python eval/run_benchmark.py first", file=sys.stderr)
        return 1
    summary = pd.read_csv(path).set_index("system")
    mix = parse_mix(a.mix) if a.mix else dict(QUERY_MIX)
    volumes = [int(float(v)) for v in a.volumes.split(",")] if a.volumes else list(VOLUMES)
    try:
        print(report(summary, mix, volumes))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
