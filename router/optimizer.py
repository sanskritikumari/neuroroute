"""Threshold optimizer: learn the per-risk acceptance thresholds from labelled runs.

    opt = ThresholdOptimizer(cfg, logger)
    opt.maybe_update()            # call after logging a labelled query; updates every N labelled queries
    opt.update()                  # force an update now
    opt.history()                 # DataFrame of every update: tier, before, after, evidence

A query escalates when the first (cheapest) answer's confidence is below the threshold for its
risk tier. With ground truth, each labelled query in the window tells us about that decision:

  * unnecessary escalation   cheap answer was CORRECT but confidence < threshold     → threshold too high
  * confident and wrong      cheap answer was WRONG  but confidence >= threshold     → threshold too low

Per risk tier, every candidate threshold t is scored with
    loss(t) = escalation_cost * #{correct, conf < t}  +  error_cost[tier] * #{wrong, conf >= t}
(errors cost more on high-risk queries). The best t is the target, and the threshold moves
``learning_rate`` of the way toward it, at most ``max_step`` per update, within per-tier bounds.
Tiers with fewer than ``min_samples`` labelled queries are left unchanged.

Only confidence-driven decisions are used. Queries escalated purely by the high-risk rule still
contribute their cheap answer's (confidence, correct) point, because the threshold question,
"would we have accepted it?", is the same.

Outputs:
  * data/thresholds.json               current thresholds (loaded at startup by config.apply_learned_thresholds)
  * logs/thresholds_history.jsonl      one line per tier per update: before, after, target and the evidence
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from config import CONFIG, Config
from logger import RunLogger

TIERS = ("low", "medium", "high")


@dataclass
class TierUpdate:
    update_id: int
    timestamp: float
    tier: str
    before: float
    after: float
    target: Optional[float]
    n: int
    unnecessary_escalations: int        # correct but below threshold (at the old threshold)
    confident_wrong: int                # wrong but at/above threshold (at the old threshold)
    accuracy_cheap: Optional[float]     # share of cheap answers that were correct
    loss_before: Optional[float]
    loss_after: Optional[float]
    note: str = ""
    # escalation_cost * unnecessary - error_cost * confident_wrong: > 0 pushes the threshold down, < 0 up
    weighted_pressure: Optional[float] = None


def cheap_points(runs: list[dict]) -> dict[str, list[tuple[float, bool]]]:
    """(confidence, correct) of the FIRST step's answer, per risk tier, from labelled runs."""
    pts: dict[str, list] = {t: [] for t in TIERS}
    for r in runs:
        steps = r.get("steps") or []
        if not steps or steps[0].get("correct") is None or r.get("risk") not in pts:
            continue
        pts[r["risk"]].append((float(steps[0]["confidence"]), bool(steps[0]["correct"])))
    return pts


def loss(points: list[tuple[float, bool]], t: float, err_cost: float, esc_cost: float) -> float:
    """Cost of threshold ``t``: unnecessary escalations x esc_cost + confident-wrong answers x err_cost."""
    unnecessary = sum(1 for c, ok in points if ok and c < t)
    wrong_accepted = sum(1 for c, ok in points if not ok and c >= t)
    return esc_cost * unnecessary + err_cost * wrong_accepted


class ThresholdOptimizer:
    def __init__(self, cfg: Optional[Config] = None, logger: Optional[RunLogger] = None):
        self.cfg = cfg or CONFIG
        self.oc = self.cfg.optimizer
        self.logger = logger or RunLogger(self.cfg.log_path)
        self.state = self._load_state()

    # ------------------------------------------------------------- state
    def _load_state(self) -> dict:
        p = Path(self.oc.thresholds_file)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except (OSError, ValueError):
                pass
        return {"thresholds": dict(self.cfg.thresholds.accept), "n_labelled_seen": 0, "updates": 0}

    def _save_state(self) -> None:
        p = Path(self.oc.thresholds_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        p.write_text(json.dumps(self.state, indent=1))

    def _log_history(self, rows: list[TierUpdate]) -> None:
        p = Path(self.oc.history_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(asdict(r)) + "\n")

    # ------------------------------------------------------------ update
    def maybe_update(self) -> Optional[list[TierUpdate]]:
        """Update if at least ``every_n`` new labelled queries arrived since the last update."""
        if not self.oc.enabled:
            return None
        n = len(self.logger.runs(labelled_only=True))
        if n - self.state.get("n_labelled_seen", 0) < self.oc.every_n:
            return None
        return self.update(n_labelled=n)

    def target(self, tier: str, points: list[tuple[float, bool]]) -> tuple[float, float]:
        """Loss-minimising threshold over a 0.01 grid within bounds (ties → closest to current)."""
        lo, hi = self.oc.bounds[tier]
        cur = self.cfg.thresholds.accept[tier]
        grid = [round(lo + i * 0.01, 2) for i in range(int(round((hi - lo) / 0.01)) + 1)]
        scored = [(loss(points, t, self.oc.error_cost[tier], self.oc.escalation_cost), abs(t - cur), t) for t in grid]
        best = min(scored)
        return best[2], best[0]

    def update(self, n_labelled: Optional[int] = None) -> list[TierUpdate]:
        """Move each tier's threshold toward its loss-minimising target; saves the state and the history."""
        runs = self.logger.runs(labelled_only=True)
        window = runs[-self.oc.window:]
        pts = cheap_points(window)
        uid = self.state.get("updates", 0) + 1
        now, rows = time.time(), []
        for tier in TIERS:
            p = pts[tier]
            cur = float(self.cfg.thresholds.accept[tier])
            esc, err = self.oc.escalation_cost, self.oc.error_cost[tier]
            unnecessary = sum(1 for c, ok in p if ok and c < cur)
            conf_wrong = sum(1 for c, ok in p if not ok and c >= cur)
            acc = sum(ok for _, ok in p) / len(p) if p else None
            pressure = round(esc * unnecessary - err * conf_wrong, 3)
            if len(p) < self.oc.min_samples:
                rows.append(TierUpdate(uid, now, tier, cur, cur, None, len(p), unnecessary, conf_wrong, acc, None, None,
                                       f"unchanged: {len(p)} < {self.oc.min_samples} labelled samples", pressure))
                continue
            tgt, _ = self.target(tier, p)
            step = max(-self.oc.max_step, min(self.oc.max_step, self.oc.learning_rate * (tgt - cur)))
            lo, hi = self.oc.bounds[tier]
            new = round(max(lo, min(hi, cur + step)), 4)
            direction = ("lowered: unnecessary escalations dominate" if new < cur else
                         "raised: confident wrong answers dominate" if new > cur else "unchanged: already optimal")
            rows.append(TierUpdate(uid, now, tier, cur, new, tgt, len(p), unnecessary, conf_wrong,
                                   round(acc, 4) if acc is not None else None,
                                   loss(p, cur, err, esc), loss(p, new, err, esc), direction, pressure))
            self.cfg.thresholds.accept[tier] = new        # takes effect immediately for this process
        self.state["thresholds"] = dict(self.cfg.thresholds.accept)
        self.state["n_labelled_seen"] = n_labelled if n_labelled is not None else len(runs)
        self.state["updates"] = uid
        self._save_state()
        self._log_history(rows)
        return rows

    # ----------------------------------------------------------- history
    def history(self) -> pd.DataFrame:
        """Every past update (tier, before, after, target, evidence) as a DataFrame."""
        p = Path(self.oc.history_file)
        if not p.exists():
            return pd.DataFrame(columns=[f for f in TierUpdate.__dataclass_fields__])
        rows = []
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:                             # skip lines cut short or edited, like the run log
                try:
                    rec = json.loads(line) if line.strip() else None
                except ValueError:
                    rec = None
                if isinstance(rec, dict) and {"tier", "after", "timestamp"} <= set(rec):
                    rows.append(rec)
        if not rows:
            return pd.DataFrame(columns=[f for f in TierUpdate.__dataclass_fields__])
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
        return df
