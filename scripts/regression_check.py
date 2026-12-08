"""Benchmark regression gate: fail if accuracy drops or cost rises by more than 5% against a committed baseline.

    python scripts/regression_check.py                                  # results/summary.csv vs the baseline
    python scripts/regression_check.py --current /tmp/bench/latest/summary.csv
    python scripts/regression_check.py --systems all                    # gate every system in the baseline
    python scripts/regression_check.py --update                         # accept the current numbers as the baseline

Compares, per gated system (default: neuroroute):

* accuracy: fails when current < baseline × (1 − max_accuracy_drop), i.e. a relative drop of more than 5%
  (96.3% → anything below 91.5%);
* average cost per query: fails when current > baseline × (1 + max_cost_rise), a relative rise of more than 5%.

The two summaries must describe the same experiment: same split, same number of questions per system and both
simulated (or both live). Otherwise the check refuses to compare (exit 2) rather than pass or fail on noise.
Latency is reported but not gated: local steps are timed on the real clock, so it varies between machines.

Exit codes: 0 pass, 1 regression, 2 not comparable (missing file, system, column, or different experiment).
With GITHUB_STEP_SUMMARY set (GitHub Actions), the result table is also written to the job summary.

An intended change (a new tuning, a cheaper model) moves the numbers on purpose: rerun the benchmark, check the
new results, then ``--update`` and commit results/baseline_summary.csv with the change.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results" / "baseline_summary.csv"
CURRENT = ROOT / "results" / "summary.csv"
REQUIRED = ("system", "n", "accuracy", "avg_cost_usd")


class NotComparable(Exception):
    """The two summaries can't be compared (missing data or a different experiment)."""


@dataclass
class Row:
    """One gated system: baseline vs current, and whether each gate passed."""
    system: str
    acc_base: float
    acc_now: float
    cost_base: float
    cost_now: float
    lat_base: Optional[float]
    lat_now: Optional[float]
    acc_ok: bool
    cost_ok: bool

    @property
    def ok(self) -> bool:
        """Both gates passed."""
        return self.acc_ok and self.cost_ok

    @property
    def acc_change(self) -> float:
        """Relative accuracy change (−0.05 = 5% lower)."""
        return self.acc_now / self.acc_base - 1 if self.acc_base else 0.0

    @property
    def cost_change(self) -> float:
        """Relative cost change (+0.05 = 5% higher)."""
        return self.cost_now / self.cost_base - 1 if self.cost_base else (0.0 if not self.cost_now else float("inf"))


def load(path: Path) -> pd.DataFrame:
    """A summary.csv indexed by system, with the required columns checked."""
    if not Path(path).exists():
        raise NotComparable(f"{path} not found")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise NotComparable(f"{path}: missing column(s) {', '.join(missing)}")
    return df.set_index("system")


def same_experiment(base: pd.DataFrame, cur: pd.DataFrame, systems: list[str]) -> None:
    """Raise NotComparable unless split, simulated flag and question counts agree for the gated systems."""
    for col in ("split", "simulated"):
        if col in base.columns and col in cur.columns:
            b = set(base.loc[systems, col].astype(str)) if all(s in base.index for s in systems) else set()
            c = set(cur.loc[[s for s in systems if s in cur.index], col].astype(str))
            if b and c and b != c:
                raise NotComparable(f"different {col}: baseline {sorted(b)} vs current {sorted(c)}")
    for s in systems:
        if s not in cur.index:
            raise NotComparable(f"system {s!r} is in the baseline but not in the current summary")
        if int(base.loc[s, "n"]) != int(cur.loc[s, "n"]):
            raise NotComparable(f"{s}: baseline has {int(base.loc[s, 'n'])} questions, current "
                                f"{int(cur.loc[s, 'n'])} (a different split or a --limit run)")


def compare(base: pd.DataFrame, cur: pd.DataFrame, systems: list[str], max_accuracy_drop: float = 0.05,
            max_cost_rise: float = 0.05) -> list[Row]:
    """Gate each system: relative accuracy drop and relative cost rise against the baseline."""
    unknown = [s for s in systems if s not in base.index]
    if unknown:
        raise NotComparable(f"not in the baseline: {', '.join(unknown)}")
    same_experiment(base, cur, systems)
    eps = 1e-12                                     # float noise in a re-run of the same numbers is not a regression
    rows = []
    for s in systems:
        b, c = base.loc[s], cur.loc[s]
        acc_b, acc_c, cost_b, cost_c = (float(b["accuracy"]), float(c["accuracy"]), float(b["avg_cost_usd"]),
                                        float(c["avg_cost_usd"]))
        lat = lambda r: float(r["avg_latency_ms"]) if "avg_latency_ms" in r and pd.notna(r["avg_latency_ms"]) else None
        rows.append(Row(s, acc_b, acc_c, cost_b, cost_c, lat(b), lat(c),
                        acc_ok=acc_c >= acc_b * (1 - max_accuracy_drop) - eps,
                        cost_ok=cost_c <= cost_b * (1 + max_cost_rise) + eps))
    return rows


def report(rows: list[Row], max_accuracy_drop: float, max_cost_rise: float) -> str:
    """Markdown table of the comparison, with the verdict."""
    out = [f"### Benchmark regression check (fail if accuracy drops > {max_accuracy_drop:.0%} or cost rises > "
           f"{max_cost_rise:.0%}, relative to the baseline)", "",
           "| System | Accuracy (baseline → now) | Change | Avg cost / query (baseline → now) | Change | "
           "Avg latency (info) | Result |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lat = (f"{r.lat_base:,.0f} → {r.lat_now:,.0f} ms" if r.lat_base is not None and r.lat_now is not None else "—")
        verdict = "✅ pass" if r.ok else "❌ " + " and ".join(
            x for x, bad in (("accuracy dropped", not r.acc_ok), ("cost rose", not r.cost_ok)) if bad)
        out.append(f"| {r.system} | {r.acc_base:.1%} → {r.acc_now:.1%} | {r.acc_change:+.1%} "
                   f"({(r.acc_now - r.acc_base) * 100:+.1f} pts) | ${r.cost_base:.6f} → ${r.cost_now:.6f} | "
                   f"{r.cost_change:+.1%} | {lat} | {verdict} |")
    failed = [r.system for r in rows if not r.ok]
    out += ["", f"**{'FAILED' if failed else 'PASSED'}**" + (f": {', '.join(failed)}" if failed else
                                                               f": {len(rows)} system(s) within limits")]
    return "\n".join(out)


def main(argv: Optional[list] = None) -> int:
    """Command line: compare, print, write the GitHub job summary; exit 0 / 1 / 2."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--current", default=str(CURRENT))
    ap.add_argument("--systems", default="neuroroute", help="comma-separated, or 'all' (every baseline system)")
    ap.add_argument("--max-accuracy-drop", type=float, default=0.05, help="relative; 0.05 = 5%% of the baseline")
    ap.add_argument("--max-cost-rise", type=float, default=0.05, help="relative; 0.05 = 5%% of the baseline")
    ap.add_argument("--update", action="store_true", help="copy --current over --baseline and exit")
    a = ap.parse_args(argv)
    if a.update:
        if not Path(a.current).exists():
            print(f"{a.current} not found", file=sys.stderr)
            return 2
        shutil.copyfile(a.current, a.baseline)
        print(f"baseline updated: {a.current} -> {a.baseline} (commit it with the change that moved the numbers)")
        return 0
    try:
        base, cur = load(Path(a.baseline)), load(Path(a.current))
        systems = list(base.index) if a.systems == "all" else [s.strip() for s in a.systems.split(",") if s.strip()]
        rows = compare(base, cur, systems, a.max_accuracy_drop, a.max_cost_rise)
    except NotComparable as e:
        msg = f"### Benchmark regression check\n\n**NOT COMPARABLE**: {e}"
        print(msg, file=sys.stderr)
        _job_summary(msg)
        return 2
    text = report(rows, a.max_accuracy_drop, a.max_cost_rise)
    print(text)
    _job_summary(text)
    return 0 if all(r.ok for r in rows) else 1


def _job_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
