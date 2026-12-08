"""Escalation policy: after each execution, decide whether to climb the ladder.

    small  →  rag_medium  →  large  →  multi_verify
    (small)   (RAG + medium) (large)   (large ‖ medium → verifier)

Escalate when:
  * confidence < threshold for the query's risk tier (``config.thresholds.accept``: low / medium / high), or
  * the risk tier is high and the query hasn't reached ``escalation.high_risk_min_tier`` yet, even if
    confident (``escalation.escalate_high_risk_always``). High-risk queries jump straight to that tier.
    With ``escalation.high_risk_direct`` (default) the pipeline plans them there from the start, so this
    rule only fires when that is switched off.

Stop when (checked in this order, and the reason is logged):
  1. confidence is at or above the threshold and no high-risk rule applies     → "confident"
  2. the budget is exhausted (a step hit a hard stop)                          → "budget_exhausted"
  3. already on the top tier                                                    → "top_tier"
  4. escalation steps used >= min(budget.max_escalation_steps, thresholds.max_escalations) → "max_steps"
  5. the next tier's expected cost / latency doesn't fit the remaining budget  → "budget_exhausted", or
     "budget_limited" when it is the caller's cap (neuroroute(max_cost_usd=, max_latency_ms=)) that blocks it.
     Before stopping, every other tier above the current one is tried, most capable first: the first that fits
     is taken instead ("skipped to the best affordable tier").
Expected cost / latency of an attempt come from the logged per-tier averages (config.budgets.tier_costs,
scripts/tier_costs.py), else from the graph's planning estimate (router/budget.expected_attempt).

Every decision, escalate or stop, is returned as an ``EscalationDecision`` with a human-readable
reason, and the pipeline logs it.

Human-review exit (``review_exit``): once the ladder stops, if the best attempt's confidence is still below the
threshold for the query's risk tier AND risk >= ``escalation.risk_gate``, the answer is not returned as final.
The result gets status "needs_human_review" with the best answer, its confidence, the signals behind it and a
plain-English reason. ``review_count()`` counts how many queries took this exit in this process.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Optional

from config import CONFIG, Config
from router.budget import Budget, calibrate_graph, expected_attempt
from router.estimator import Estimate
from router.graph_builder import ExecutionGraph, GraphBuilder


@dataclass
class EscalationDecision:
    step: int                         # escalation step this decision would start (1 = first escalation)
    escalate: bool
    from_tier: str
    to_tier: Optional[str]
    trigger: str                      # low_confidence | high_risk | low_confidence+high_risk | stop
    stop_reason: Optional[str]        # confident | budget_exhausted | budget_limited | top_tier | max_steps | escalation_disabled
    reason: str
    confidence: float
    threshold: float
    risk: float
    risk_tier: str
    expected_cost_usd: float = 0.0
    expected_latency_ms: float = 0.0
    expected_source: str = ""         # "logged average of N attempts" | "planning estimate"
    skipped_tier: Optional[str] = None  # the tier that did not fit the budget, when a cheaper/other one was taken

    def to_dict(self) -> dict:
        """JSON-serialisable view of the decision, for logs and the dashboard."""
        return asdict(self)


_REVIEW_LOCK = threading.Lock()
_REVIEW = {"checked": 0, "flagged": 0}

TIER_WORDS = {"small": "the small model", "rag_medium": "retrieval and the medium model", "large": "the large model",
              "multi_verify": "two models and a verifier"}
SIGNAL_WORDS = {"verifier": "the verifier's score", "grounding": "grounding in the sources", "logprob": "token probability",
                "cross_model": "agreement between models", "self_reported": "the model's own confidence",
                "self_consistency": "self-consistency across samples"}
STOP_WORDS = {"top_tier": "there is no higher tier left to try", "max_steps": "the escalation step limit was reached",
              "budget_exhausted": "the query's budget ran out", "escalation_disabled": "escalation is switched off",
              "budget_limited": "your cost or latency cap left no affordable higher tier",
              "confident": "the ladder stopped"}


def review_count() -> dict:
    """How many finished queries were checked for the human-review exit in this process, and how many took it."""
    with _REVIEW_LOCK:
        return dict(_REVIEW)


def reset_review_count() -> None:
    """Zero the human-review counter (tests, or the start of a benchmark run)."""
    with _REVIEW_LOCK:
        _REVIEW.update(checked=0, flagged=0)


class EscalationPolicy:
    def __init__(self, cfg: Optional[Config] = None, builder: Optional[GraphBuilder] = None):
        self.cfg = cfg or CONFIG
        self.builder = builder or GraphBuilder(self.cfg)
        self.ladder = list(self.cfg.escalation.ladder)

    def threshold(self, risk_tier: str) -> float:
        """Acceptance threshold (minimum confidence to stop) for a risk tier."""
        return float(self.cfg.thresholds.accept[risk_tier])

    def review_exit(self, *, estimate: Estimate, answer: str, confidence: float, tier: str, attempts: int,
                    stop_reason: Optional[str], confidence_detail: Optional[dict] = None) -> Optional[dict]:
        """After the last attempt: the human-review exit, or None when the answer may be returned as final.
        Taken when the best confidence is below the risk tier's threshold AND risk >= ``escalation.risk_gate``.
        An empty answer is a failure, not a review case. Counts every check and every exit (``review_count``)."""
        thr = self.threshold(estimate.risk_tier)
        gate = float(self.cfg.escalation.risk_gate)
        flag = bool(answer) and confidence < thr and estimate.risk >= gate
        with _REVIEW_LOCK:
            _REVIEW["checked"] += 1
            _REVIEW["flagged"] += int(flag)
        if not flag:
            return None
        signals = {k: v.get("value") for k, v in (confidence_detail or {}).get("signals", {}).items()
                   if v.get("value") is not None}
        weakest = min(signals, key=signals.get) if signals else None
        topic = f"{estimate.risk_category} " if estimate.risk_category not in ("", "none") else ""
        tries = "1 attempt" if attempts == 1 else f"{attempts} attempts"
        reason = (f"This is a high-stakes {topic}question (risk {estimate.risk:.2f}, review gate {gate:.2f}). "
                  f"After {tries}, ending with {TIER_WORDS.get(tier, tier)}, the best answer's confidence is "
                  f"{confidence:.2f}, below the {thr:.2f} required at {estimate.risk_tier} risk, and "
                  f"{STOP_WORDS.get(stop_reason or '', 'the ladder stopped')}. "
                  + (f"The weakest signal is {SIGNAL_WORDS.get(weakest, weakest.replace('_', ' '))} "
                     f"({signals[weakest]:.2f}). " if weakest else "")
                  + "A person should check this answer before it is used.")
        return {"status": "needs_human_review", "best_answer": answer, "confidence": round(confidence, 4),
                "threshold": thr, "risk": round(estimate.risk, 4), "risk_gate": gate, "risk_tier": estimate.risk_tier,
                "risk_category": estimate.risk_category, "signals": signals, "final_tier": tier, "attempts": attempts,
                "stop_reason": stop_reason, "reason": reason}

    def max_steps(self, budget: Budget) -> int:
        """Escalation steps allowed: the smaller of the budget's limit and thresholds.max_escalations."""
        return min(budget.max_escalation_steps, self.cfg.thresholds.max_escalations)

    @staticmethod
    def incremental_cost(graph: ExecutionGraph, prior: dict) -> tuple[float, float]:
        """Expected (ms, usd) of a graph, not counting context nodes that will be reused."""
        nm0 = graph.node_map
        reuse: set = set()
        for st in graph.stages:            # same rule as the executor: answers only if all inputs are reused
            for nid in st:
                p, n = prior.get(nid), nm0[nid]
                if p and p["component"] == n.component and p["params"] == n.params and (
                        n.role in ("context", "tool") or (n.role in ("answer", "second_opinion")
                                                          and all(d in reuse for d in n.depends_on))):
                    reuse.add(nid)
        nm, ms = graph.node_map, 0.0
        for st in graph.stages:
            todo = [nm[i] for i in st if i not in reuse]
            ms += max((n.expected_ms for n in todo), default=0.0)
        return ms, sum(n.expected_usd for n in graph.nodes if n.id not in reuse)

    def decide(self, *, query: str, estimate: Estimate, tier: str, confidence: float, budget: Budget,
               steps_done: int, budget_exhausted: bool, prior: Optional[dict] = None,
               has_image: bool = False) -> tuple[EscalationDecision, Optional[ExecutionGraph]]:
        """Decide whether to climb the ladder after a step: returns (decision with its reason, next graph or None)."""
        esc = self.cfg.escalation
        rt = estimate.risk_tier
        thr = self.threshold(rt)
        idx = self.ladder.index(tier)
        abl = self.cfg.ablation
        low = abl.confidence_check and confidence < thr       # ablation: confidence never triggers escalation
        min_idx = self.ladder.index(esc.high_risk_min_tier)
        high_need = esc.escalate_high_risk_always and rt == "high" and idx < min_idx
        base = dict(step=steps_done + 1, from_tier=tier, confidence=round(confidence, 4), threshold=thr,
                    risk=estimate.risk, risk_tier=rt)

        def stop(code: str, why: str):
            return EscalationDecision(escalate=False, to_tier=None, trigger="stop", stop_reason=code, reason=why, **base), None

        if not abl.escalation:
            return stop("escalation_disabled", "escalation is disabled (ablation)")
        if not low and not high_need:
            return stop("confident", f"confidence {confidence:.2f} >= {thr:.2f} threshold for {rt} risk")
        why_parts = []
        if low:
            why_parts.append(f"confidence {confidence:.2f} < {thr:.2f} threshold for {rt} risk")
        if high_need:
            why_parts.append(f"high risk ({estimate.risk:.2f}, {estimate.risk_category}) requires '{esc.high_risk_min_tier}' "
                             f"regardless of confidence")
        why = "; ".join(why_parts)
        if budget_exhausted or budget.stopped:
            return stop("budget_exhausted", f"{why}, but the budget is exhausted ({budget.stopped or 'hard stop'})")
        if idx >= len(self.ladder) - 1:
            return stop("top_tier", f"{why}, but '{tier}' is already the top tier")
        if steps_done >= self.max_steps(budget):
            return stop("max_steps", f"{why}, but {steps_done} of {self.max_steps(budget)} escalation steps are used")

        nxt = self.ladder[min_idx] if high_need else self.ladder[idx + 1]
        # escalating only for the high-risk rule: the evidence was fine, so keep retrieval as it was (reusable)
        keep = (prior or {}).get("rag", {}).get("params") if (high_need and not low) else None

        def price(t: str):
            g = self.builder.build_tier(query, estimate, t, has_image, keep_rag_params=keep)
            plan_ms, plan_usd = self.incremental_cost(g, prior or {})
            ms, usd, src = expected_attempt(t, False, plan_ms, plan_usd, self.cfg, estimate.risk_tier)
            calibrate_graph(g, ms, usd, plan_ms, plan_usd)       # the executor checks against the same estimate
            return g, ms, usd, src

        graph, ms, usd, src = price(nxt)
        d = budget.check(ms, usd, escalation=True)
        skipped = None
        if d.stop:
            blocked = f"'{nxt}' (~${usd:.5f}, ~{ms:.0f} ms, {src}) doesn't fit: {d.reason}"
            capped = budget.limited_by_caps(ms, usd)
            alt = None
            if "escalation limit" not in d.reason:          # money or time: look for another tier that fits
                for t in reversed(self.ladder[idx + 1:]):     # most capable first
                    if t == nxt:
                        continue
                    g2, ms2, usd2, src2 = price(t)
                    if not budget.check(ms2, usd2, escalation=True).stop:
                        alt = (t, g2, ms2, usd2, src2)
                        break
            if alt is None:
                return stop("budget_limited" if capped else "budget_exhausted",
                            f"{why}, but {blocked}" + (", and no other tier above fits" if idx + 2 < len(self.ladder) else ""))
            skipped, (nxt, graph, ms, usd, src) = nxt, alt
            why += f"; {blocked}, so skipped to '{nxt}', the most capable tier that fits"
        trigger = "low_confidence+high_risk" if (low and high_need) else ("high_risk" if high_need else "low_confidence")
        return EscalationDecision(escalate=True, to_tier=nxt, trigger=trigger, stop_reason=None,
                                  reason=f"{why} → escalate {tier} → {nxt}", expected_cost_usd=round(usd, 7),
                                  expected_latency_ms=round(ms, 1), expected_source=src, skipped_tier=skipped,
                                  **base), graph
