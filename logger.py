"""Run logger: one JSONL record per query in logs/runs.jsonl (append-only).

    logger = RunLogger()
    logger.log_result(result, gold="150 mg")        # correctness computed when the gold answer is known
    logger.label(query_id, gold="150 mg")           # ...or attach a label later (appended, never rewritten)
    logger.runs(labelled_only=True)                 # runs with labels merged in
    logger.dataframe()                              # one row per query, for the dashboard / plots

Record (``type: "run"``, schema 2):
    query_id, timestamp, query, answer, status
    scores            estimator output: difficulty, risk, risk_category, needs_*, p_*, its own latency and cost
    graph             initial pattern / signature / nodes, plus the tiers climbed
    confidence        final score, threshold, risk tier, individual signals, whether self-consistency ran
    escalated, escalations (every decision with its reason), escalation_steps (reasons only)
    steps             per step: tier, answer, confidence, cost, latency, correct (if gold known)
    path, models_used, cost_usd, latency_ms, budget, budget_exhausted, needs_human_review
    correct, gold     final-answer correctness, when known
    thresholds_used   the acceptance thresholds in force for this query (the optimizer needs them)
    trace             full node-level trace

Label events (``type: "label"``) carry query_id, gold and correct, and are merged into their run on read.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

import pandas as pd

from config import CONFIG

if TYPE_CHECKING:
    from pipeline import NeuroRouteResult

REQUIRED = ("query_id", "timestamp", "query", "answer", "path", "models_used", "confidence",
            "latency_ms", "cost_usd", "escalated")
SCHEMA = 2


def _correct(answer: str, gold: Optional[str], aliases=None, answer_type: Optional[str] = None) -> Optional[bool]:
    """Deterministic correctness for logging (no LLM calls: free text uses key-point coverage)."""
    if gold is None:
        return None
    from eval.scoring import is_correct

    return bool(is_correct(answer, gold, aliases, answer_type))


def record_from_result(result: NeuroRouteResult, gold: Optional[str] = None, aliases: Optional[Iterable[str]] = None, thresholds: Optional[dict] = None,
                       answer_type: Optional[str] = None) -> dict:
    """Build the JSONL record for a pipeline.NeuroRouteResult."""
    r = result
    g0 = r.graphs[0] if r.graphs else {}
    cd = r.confidence_detail or {}
    return {
        "type": "run", "schema": SCHEMA,
        "query_id": r.query_id, "timestamp": time.time(), "query": r.query, "answer": r.answer, "status": r.status,
        "simulated": bool(getattr(r, "simulated", False)),
        "scores": {k: r.estimate.get(k) for k in (
            "difficulty", "risk", "risk_category", "needs_retrieval", "needs_tool", "needs_vision", "p_retrieval",
            "p_tool", "p_vision", "source", "latency_ms", "cost_usd", "reasoning")},
        "graph": {"initial_pattern": g0.get("pattern"), "initial_signature": g0.get("signature"),
                  "initial_nodes": [{"id": n["id"], "component": n["component"], "depends_on": n["depends_on"]}
                                    for n in g0.get("nodes", [])],
                  "tiers": [s["tier"] for s in r.steps], "final_tier": r.final_tier},
        "confidence": round(r.confidence, 4), "threshold": r.threshold, "risk": r.risk_tier,
        "met_threshold": r.met_threshold,
        "confidence_signals": {k: v.get("value") for k, v in cd.get("signals", {}).items()},
        "self_consistency_computed": cd.get("self_consistency_computed", False),
        "escalated": r.escalated, "escalations": r.escalations,
        "escalation_steps": [e["reason"] for e in r.escalations if e["escalate"]],
        "steps": [{**s, "correct": _correct(s["answer"], gold, aliases, answer_type)} for s in r.steps],
        "path": r.path, "models_used": r.models_used, "cost_usd": r.total_cost_usd,
        "latency_ms": round(r.total_latency_ms, 1), "budget": r.budget, "budget_exhausted": r.budget_exhausted,
        "needs_human_review": r.needs_human_review, "review_reason": (r.review or {}).get("reason", ""),
        "budget_limited": bool(getattr(r, "budget_limited", False)), "budget_notes": list(getattr(r, "budget_notes", [])),
        "stop_reason": r.stop_reason, "cache_hit": getattr(r, "cache_hit", None),
        "gold": gold, "answer_type": answer_type, "correct": _correct(r.answer, gold, aliases, answer_type),
        "thresholds_used": dict(thresholds) if thresholds else None,
        "trace": [{k: v for k, v in t.items() if k != "metadata"} for t in r.trace],
    }


class RunLogger:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or CONFIG.log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.skipped_lines = 0                 # unreadable lines met by the last read()

    # ------------------------------------------------------------- write
    def _append(self, obj: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, default=str, ensure_ascii=False) + "\n")

    def log(self, record: dict) -> dict:
        """Append a raw run record (must contain the required fields)."""
        missing = [k for k in REQUIRED if k not in record]
        if missing:
            raise ValueError(f"run record missing required fields: {missing}")
        record.setdefault("type", "run")
        self._append(record)
        return record

    def log_result(self, result: NeuroRouteResult, gold: Optional[str] = None, aliases: Optional[Iterable[str]] = None, thresholds: Optional[dict] = None,
                   answer_type: Optional[str] = None) -> dict:
        """Append the record for a pipeline result; correctness is filled in when ``gold`` is given."""
        return self.log(record_from_result(result, gold, aliases, thresholds, answer_type))

    def label(self, query_id: str, gold: Optional[str] = None, correct: Optional[bool] = None,
              aliases: Optional[Iterable[str]] = None,
              answer_type: Optional[str] = None) -> dict:
        """Attach ground truth to an earlier run (appended; merged on read)."""
        if gold is None and correct is None:
            raise ValueError("give gold and/or correct")
        ev = {"type": "label", "query_id": query_id, "timestamp": time.time(), "gold": gold, "correct": correct,
              "aliases": list(aliases or []), "answer_type": answer_type}
        self._append(ev)
        return ev

    # -------------------------------------------------------------- read
    def read(self) -> list[dict]:
        """Raw lines (runs and labels). A line that is not a JSON object (a write cut short, a hand edit) is skipped
        and counted in ``self.skipped_lines`` rather than breaking every reader of the log."""
        self.skipped_lines = 0
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    rec = None
                if isinstance(rec, dict):
                    out.append(rec)
                else:
                    self.skipped_lines += 1
        return out

    def runs(self, labelled_only: bool = False) -> list[dict]:
        """Run records with later label events merged in (step correctness recomputed from gold)."""
        rows = self.read()
        labels = {r["query_id"]: r for r in rows if r.get("type") == "label" and "query_id" in r}
        out = []
        for r in rows:
            if r.get("type", "run") != "run" or "query_id" not in r:
                continue
            lab = labels.get(r["query_id"])
            if lab is not None:
                r = dict(r)
                if lab.get("gold") is not None:
                    r["gold"] = lab["gold"]
                    at = lab.get("answer_type")
                    r["correct"] = _correct(r["answer"], lab["gold"], lab.get("aliases"), at)
                    r["steps"] = [{**s, "correct": _correct(s.get("answer", ""), lab["gold"], lab.get("aliases"), at)}
                                  for s in r.get("steps", [])]
                if lab.get("correct") is not None:
                    r["correct"] = lab["correct"]
            if labelled_only and r.get("correct") is None:
                continue
            out.append(r)
        return out

    def dataframe(self) -> pd.DataFrame:
        """One row per logged query (labels merged in), for the dashboard and analyses."""
        rows = self.runs()
        if not rows:
            return pd.DataFrame(columns=list(REQUIRED) + ["correct"])
        flat: list[dict[str, Any]] = []
        for r in rows:              # .get throughout: records written by older versions lack newer fields
            sc = r.get("scores") or r.get("estimate") or {}
            path = r.get("path") or []
            flat.append({
                "time": pd.to_datetime(r.get("timestamp"), unit="s", errors="coerce"), "query_id": r["query_id"],
                "query": r.get("query", ""), "answer": r.get("answer", ""), "correct": r.get("correct"),
                "confidence": r.get("confidence"), "threshold": r.get("threshold"), "risk": r.get("risk"),
                "difficulty": sc.get("difficulty"), "risk_score": sc.get("risk"),
                "path": " → ".join(path) if isinstance(path, list) else str(path),
                "tiers": " → ".join((r.get("graph") or {}).get("tiers", [])), "escalated": bool(r.get("escalated", False)),
                "escalation_reasons": "; ".join(r.get("escalation_steps") or []), "cost_usd": r.get("cost_usd", 0.0),
                "latency_ms": r.get("latency_ms", 0.0), "status": r.get("status"),
                "needs_human_review": bool(r.get("needs_human_review", False)),
                "review_reason": r.get("review_reason", ""), "budget_limited": bool(r.get("budget_limited", False)),
                "models_used": ", ".join(r.get("models_used") or []), "simulated": bool(r.get("simulated", False)),
            })
        return pd.DataFrame(flat)

    def clear(self) -> None:
        """Delete the log file."""
        if self.path.exists():
            self.path.unlink()
