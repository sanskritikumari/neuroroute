"""The whole system in one call.

    from pipeline import neuroroute
    result = neuroroute("What is the maximum daily dose of Zorvatin for adults?")
    result.answer, result.confidence, result.escalations, result.trace
    result.to_dict()          # JSON-serialisable

Flow:
    estimator → graph builder → executor (+ confidence) → escalation policy
        ↑                                                        │
        └──────────── next tier's graph, same budget ────────────┘

* One Budget per query, shared by every step (the estimator's cost is charged once).
* Escalation steps reuse context nodes already run (same component + params), so RAG and
  calculator results aren't paid for twice.
* Each step's answer is scored by confidence.py. The final answer is the highest-confidence step
  (``config.escalation.final_answer = "best"``) or the last one ("last").
* Every escalation decision, escalate or stop, is logged with its reason. The run goes to
  logs/runs.jsonl with the full trace.
* Caller budget (``neuroroute(..., max_cost_usd=, max_latency_ms=)``): caps the query's budget. Before every
  attempt the next tier's cost and latency are estimated from logged averages (config.budgets.tier_costs); an
  attempt that doesn't fit is replaced by the most capable tier that does, or the query stops. ``budget_limited``
  says the caps changed what ran; status "budget_limited" when that left the answer below its threshold.
* Human-review exit (escalation.EscalationPolicy.review_exit): when no attempt reaches the risk tier's threshold
  and risk >= ``escalation.risk_gate``, status is "needs_human_review"; ``review`` holds the best answer, its
  confidence, the signals and a plain-English reason.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from components import build_components
from config import CONFIG, Config, apply_learned_thresholds
from escalation import EscalationPolicy
from executor import ExecutionResult, Executor, provisional_select
from logger import RunLogger
from router.budget import Budget, assign_budget
from router.estimator import ComplexityEstimator, heuristic_opinion
from router.graph_builder import GraphBuilder
from router.optimizer import ThresholdOptimizer
from validation import validate_query


@dataclass
class NeuroRouteResult:
    query_id: str
    query: str
    answer: str
    confidence: float
    threshold: float
    met_threshold: bool
    status: str                       # answered | needs_human_review | budget_limited | low_confidence | budget_exhausted | failed
    needs_human_review: bool
    budget_exhausted: bool
    stop_reason: str
    risk: float
    risk_tier: str
    risk_category: str
    final_tier: str
    answer_step: int
    escalated: bool
    escalations: list                 # every decision (escalate and the final stop), with reasons
    steps: list                       # per step: tier, graph signature, answer, confidence, cost, latency
    total_cost_usd: float
    total_latency_ms: float
    wall_ms: float
    path: list
    models_used: list
    trace: list                       # every node of every step (with its step index)
    estimate: dict
    budget: dict
    confidence_detail: Optional[dict] = None
    graphs: list = field(default_factory=list)
    correct: Optional[bool] = None            # when a gold answer was given
    thresholds_used: dict = field(default_factory=dict)
    optimizer_update: Optional[list] = None   # threshold changes triggered by this query, if any
    simulated: bool = False                   # LLM_PROVIDER=mock: every model call was simulated
    planned_jump: Optional[dict] = None       # high risk planned straight at a higher tier: from_tier, to_tier, reason
    review: Optional[dict] = None             # the human-review exit: best answer, confidence, signals, reason
    budget_limited: bool = False              # the caller's max_cost_usd / max_latency_ms changed what ran
    budget_notes: list = field(default_factory=list)   # plain-English: what the caps changed, and why
    cache_hit: Optional[dict] = None          # answered by the semantic cache: similarity, cached query, original cost

    def to_dict(self) -> dict[str, Any]:
        """Everything about the run as a JSON-serialisable dict."""
        return asdict(self)

    def log_record(self) -> dict:
        """Compact record of the run (path, models, confidence, cost, latency, escalations) for logs."""
        return {
            "query_id": self.query_id, "timestamp": time.time(), "query": self.query, "answer": self.answer,
            "path": self.path, "models_used": self.models_used, "confidence": round(self.confidence, 4),
            "latency_ms": round(self.total_latency_ms, 1), "cost_usd": self.total_cost_usd,
            "escalated": self.escalated, "planned_jump": self.planned_jump, "review": self.review,
            "escalation_steps": [e["reason"] for e in self.escalations if e["escalate"]],
            "escalations": self.escalations, "status": self.status, "stop_reason": self.stop_reason,
            "budget_exhausted": self.budget_exhausted, "needs_human_review": self.needs_human_review,
            "review_reason": (self.review or {}).get("reason", ""), "budget_limited": self.budget_limited,
            "budget_notes": self.budget_notes, "cache_hit": self.cache_hit,
            "risk": self.risk_tier, "risk_score": self.risk, "risk_category": self.risk_category,
            "final_tier": self.final_tier, "threshold": self.threshold,
            "confidence_signals": {k: v.get("value") for k, v in (self.confidence_detail or {}).get("signals", {}).items()},
            "steps": self.steps, "estimate": self.estimate, "budget": self.budget,
            "trace": [{k: v for k, v in t.items() if k != "metadata"} for t in self.trace],
        }


class NeuroRoute:
    """Holds the long-lived pieces (components, estimator, builder, executor, policy)."""

    def __init__(self, cfg: Optional[Config] = None, components: Optional[dict] = None,
                 estimator: Optional[ComplexityEstimator] = None, logger: Optional[RunLogger] = None):
        self.cfg = cfg or CONFIG
        self.components = components if components is not None else build_components(self.cfg)
        self.estimator = estimator or ComplexityEstimator(self.cfg)
        self.builder = GraphBuilder(self.cfg)
        # ablation: without the confidence check, take each step's answer as-is (no verifier / self-consistency)
        self.executor = Executor(self.cfg, self.components,
                                 selector=None if self.cfg.ablation.confidence_check else provisional_select)
        self.policy = EscalationPolicy(self.cfg, self.builder)
        self.logger = logger or RunLogger(self.cfg.log_path)
        if self.cfg.optimizer.load_learned:
            apply_learned_thresholds(self.cfg)                 # thresholds learned online in earlier sessions
        self.optimizer = ThresholdOptimizer(self.cfg, self.logger)
        self.on_event: Optional[Callable[[dict], None]] = None   # live progress (see ``watch``)
        # optional: pick the first rung from the estimate (router/learned.py); None keeps the rule-based graph builder.
        # Escalation, the high-risk rule, budgets and the review exit work as usual after it.
        self.tier_chooser: Optional[Callable[[str, Any], Optional[str]]] = None
        # optional: a contextual bandit (router/bandit.py) that picks the first rung and learns from labelled runs
        self.bandit: Optional[Any] = None
        self._bandit_pick: Optional[tuple] = None

    def watch(self, listener: Optional[Callable[[dict], None]]) -> "NeuroRoute":
        """Send live progress to ``listener``: {"type": "attempt", "step", "tier", "graph"} before each attempt, the
        executor's {"type": "node", "step", "node_id", "state"} events, {"type": "decision", ...} after each attempt,
        {"type": "stage", "stage"} as the run moves through estimating → building_graph → executing →
        checking_confidence (executing / checking repeat per attempt), and {"type": "finished", "status"} at the end.
        Returns self."""
        self.on_event = listener
        self.executor.on_event = listener
        return self

    def _emit(self, **event: Any) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 - the UI must never break routing
                pass

    def _prior(self, graph, prior: dict) -> dict:
        """Context / tool results from this step, reusable by later steps."""
        out = dict(prior)
        for n in graph.nodes:
            r = self.executor.last_results.get(n.id)
            if n.role in ("context", "tool", "answer", "second_opinion") and r is not None \
                    and not r["metadata"].get("error"):
                ctx = {k: v for k, v in self.executor.last_contexts.get(n.id, {}).items() if k != "timeout_s"}
                out[n.id] = {"component": n.component, "params": dict(n.params), "result": r, "context": ctx}
        return out

    def _affordable_first(self, query: str, est, graph, tier: str, budget: Budget, has_image: bool, notes: list):
        """Before the first attempt: keep the planned graph if its expected cost fits the capped budget (the
        estimator's own cost included), else the most capable ladder tier below it that fits. None if none fits."""
        from router.budget import calibrate_graph, expected_attempt

        ladder = list(self.cfg.escalation.ladder)
        pre_ms, pre_usd = float(est.latency_ms or 0.0), float(est.cost_usd or 0.0)
        plan = (graph.expected_latency_ms, graph.expected_cost_usd)
        ms, usd, src = expected_attempt(tier, True, *plan, self.cfg, est.risk_tier)
        d = budget.check(pre_ms + ms, pre_usd + usd)
        if not d.stop:
            calibrate_graph(graph, ms, usd, *plan)
            return graph, tier
        blocked = f"the planned '{tier}' attempt (~${usd:.5f}, ~{ms:.0f} ms, {src}) doesn't fit: {d.reason}"
        below = ladder[:ladder.index(tier)] if tier in ladder else ladder[:-1]
        for t in reversed(below):                              # most capable first
            g = self.builder.build_tier(query, est, t, has_image)
            plan2 = (g.expected_latency_ms, g.expected_cost_usd)
            ms2, usd2, src2 = expected_attempt(t, True, *plan2, self.cfg, est.risk_tier)
            if not budget.check(pre_ms + ms2, pre_usd + usd2).stop:
                calibrate_graph(g, ms2, usd2, *plan2)
                g.budget = budget.to_dict()
                g.notes.append(f"budget cap: {blocked}; started at '{t}' instead")
                notes.append(f"Before starting: {blocked}, so it started at '{t}', the most capable tier that fits "
                             f"(~${usd2:.5f}, ~{ms2:.0f} ms).")
                return g, t
        notes.append(f"Before starting: {blocked}, and no cheaper tier fits either, so nothing was run.")
        return None

    def _stopped_before_start(self, qid, query, est, graph, tier, budget, notes, thresholds_used, t0, jump, log,
                              gold, aliases, answer_type) -> NeuroRouteResult:
        """The caller's caps leave no affordable attempt: no answer, status "budget_limited"."""
        thr = self.policy.threshold(est.risk_tier)
        stop = {"step": 1, "escalate": False, "from_tier": tier, "to_tier": None, "trigger": "stop",
                "stop_reason": "budget_limited", "reason": notes[-1], "confidence": 0.0, "threshold": thr,
                "risk": est.risk, "risk_tier": est.risk_tier, "expected_cost_usd": 0.0, "expected_latency_ms": 0.0,
                "expected_source": "", "skipped_tier": None}
        result = NeuroRouteResult(
            query_id=qid, query=query, answer="", confidence=0.0, threshold=thr, met_threshold=False,
            status="budget_limited", needs_human_review=False, budget_exhausted=False, stop_reason=notes[-1],
            risk=est.risk, risk_tier=est.risk_tier, risk_category=est.risk_category, final_tier=tier, answer_step=-1,
            escalated=False, escalations=[stop], steps=[], total_cost_usd=float(est.cost_usd or 0.0),
            total_latency_ms=float(est.latency_ms or 0.0), wall_ms=round((time.perf_counter() - t0) * 1000, 2),
            path=[], models_used=[], trace=[],
            estimate={k: v for k, v in est.to_dict().items() if k not in ("heuristic", "llm")},
            budget=budget.to_dict(), graphs=[graph.to_dict()], thresholds_used=thresholds_used,
            simulated=self.cfg.mode == "mock", planned_jump=jump, budget_limited=True, budget_notes=notes)
        if log:
            self.logger.log_result(result, gold, aliases, thresholds_used, answer_type)
        return result

    @staticmethod
    def _fixed_ladder_estimate(est):
        """The estimate as a graph builder that composes nothing would see it: risk kept (its own ablation), but no
        per-query retrieval / tool / vision needs and no difficulty, so each rung is the same for every query:
        retrieval joins from rung 2 on (p_retrieval = 1), the calculator never does (p_tool = 0)."""
        from dataclasses import replace as _replace

        return _replace(est, difficulty=0.0, needs_retrieval=False, needs_tool=False, needs_vision=False,
                        p_retrieval=1.0, p_tool=0.0, p_vision=0.0)

    def _plan_high_risk(self, query: str, est, graph, tier: str, has_image: bool):
        """High-risk queries whose first graph sits below ``escalation.high_risk_min_tier`` would be escalated there
        whatever the first step's confidence. Plan them straight at that tier (``escalation.high_risk_direct``),
        which saves the first step's answer, verifier and any self-consistency samples. Returns (graph, tier) or None."""
        esc, abl = self.cfg.escalation, self.cfg.ablation
        if not (esc.high_risk_direct and esc.escalate_high_risk_always and abl.escalation and est.risk_tier == "high"):
            return None
        ladder = list(esc.ladder)
        if tier not in ladder or ladder.index(tier) >= ladder.index(esc.high_risk_min_tier):
            return None
        g = self.builder.build_tier(query, est, esc.high_risk_min_tier, has_image)
        g.notes.append(f"high risk ({est.risk:.2f}, {est.risk_category}): planned straight at "
                       f"'{esc.high_risk_min_tier}' instead of '{tier}', which would always escalate here")
        g.budget = assign_budget(est.difficulty, est.risk, est.risk_tier, g.expected_cost_usd,
                                 g.expected_latency_ms, self.cfg).to_dict()
        return g, esc.high_risk_min_tier

    def preview(self, query: str, has_image: bool = False, max_cost_usd: Optional[float] = None,
                max_latency_ms: Optional[float] = None) -> dict:
        """The route a run would start on, and how far it could escalate, under the caller's caps: planned exactly as
        ``run`` plans its first attempt (graph builder, high-risk jump, caps, the cheaper-tier fallback), but with the
        free rule-based estimate and no model call, so a UI can redraw it on every slider move.

        Returns {"risk_tier", "risk_category", "planned_tier" (no caps), "start_tier" (None = nothing fits),
        "reach" (tiers it could escalate to within the caps, in order), "first_usd", "first_ms", "capped",
        "jump" (the high-risk jump or None), "note" (why the caps changed the plan, or ""), "signature" (the first
        graph's components, e.g. "rag → small_llm")}."""
        from router.budget import expected_attempt
        from router.estimator import ComplexityEstimator

        est = ComplexityEstimator(self.cfg, call_llm="never").estimate(query, has_image)
        if not self.cfg.ablation.risk_estimator:
            est.risk, est.risk_category = 0.0, "none"
        graph = self.builder.build(query, est, has_image)
        tier = self.builder.tier_of(graph)
        jump = None
        planned = self._plan_high_risk(query, est, graph, tier, has_image)
        if planned is not None:
            jump = {"from_tier": tier, "to_tier": planned[1]}
            graph, tier = planned
        budget = Budget.from_dict(graph.budget).apply_caps(max_cost_usd, max_latency_ms)
        notes: list[str] = []
        planned_tier = tier
        if budget.capped:
            fit = self._affordable_first(query, est, graph, tier, budget, has_image, notes)
            if fit is None:
                return {"risk_tier": est.risk_tier, "risk_category": est.risk_category, "planned_tier": planned_tier,
                        "start_tier": None, "reach": [], "first_usd": 0.0, "first_ms": 0.0, "capped": True,
                        "jump": jump, "note": notes[-1] if notes else "", "signature": ""}
            graph, tier = fit
        ms, usd, _ = expected_attempt(tier, True, graph.expected_latency_ms, graph.expected_cost_usd, self.cfg,
                                      est.risk_tier)
        ladder = list(self.cfg.escalation.ladder)
        reach, spent_ms, spent_usd = [], ms, usd
        above = ladder[ladder.index(tier) + 1:] if tier in ladder else []
        for t in above[:max(0, int(budget.max_escalation_steps))]:
            g = self.builder.build_tier(query, est, t, has_image)
            ms2, usd2, _ = expected_attempt(t, False, g.expected_latency_ms, g.expected_cost_usd, self.cfg,
                                            est.risk_tier)
            if budget.check(spent_ms + ms2, spent_usd + usd2, escalation=True).stop:
                break
            reach.append(t)
            spent_ms, spent_usd = spent_ms + ms2, spent_usd + usd2
        return {"risk_tier": est.risk_tier, "risk_category": est.risk_category, "planned_tier": planned_tier,
                "start_tier": tier, "reach": reach, "first_usd": usd, "first_ms": ms, "capped": budget.capped,
                "jump": jump, "note": notes[-1] if notes else "", "signature": graph.signature}

    def run(self, query: str, has_image: bool = False, log: bool = True, gold: Optional[str] = None,
            aliases: Optional[list] = None, answer_type: Optional[str] = None,
            image_path: Optional[str] = None, max_cost_usd: Optional[float] = None,
            max_latency_ms: Optional[float] = None, use_semantic_cache: Optional[bool] = None) -> NeuroRouteResult:
        """Route one query. With ``gold``, correctness is logged and the threshold optimizer may update.
        ``image_path``: an attached image; the vision (OCR) node reads it when the query is about it.
        ``max_cost_usd`` / ``max_latency_ms``: caller caps on this query's spend (see the module docstring).
        ``use_semantic_cache``: None follows ``semantic_cache.enabled``. A near-identical, low-risk, text-only query
        answered confidently before is returned from the cache at cost 0 (components/semantic_cache.py); high-risk
        queries are never looked up or stored."""
        has_image = has_image or bool(image_path)
        problem = validate_query(query, self.cfg.api.max_query_chars)[1]   # the HTTP API's rules and limit
        if problem and not has_image:                  # empty, too long or not text: refuse before any model call
            return NeuroRouteResult(uuid.uuid4().hex[:12], str(query)[:200], "", 0.0, 0.0, False, "failed", False,
                                    False, f"Refused before routing: {problem}", 0.0, "low", "", "", -1, False, [],
                                    [], 0.0, 0.0, 0.0, [], [], [], {}, {}, simulated=self.cfg.mode == "mock")
        cache = self._semantic_cache(use_semantic_cache) if not has_image else None
        if cache is not None:
            t0 = time.perf_counter()
            heur = heuristic_opinion(query, False, self.cfg.rag.docs_dir)
            risk = heur.risk if self.cfg.ablation.risk_estimator else 0.0
            hit, _why = cache.lookup(query, risk)
            if hit is not None:
                return self._from_cache(query, hit, heur, t0, log, gold, aliases, answer_type)
        result = self._route(query, has_image, log, gold, aliases, answer_type, image_path, max_cost_usd,
                             max_latency_ms)
        if self.bandit is not None and self._bandit_pick is not None and gold is not None and result.steps:
            from eval.scoring import is_correct

            feats, rung = self._bandit_pick
            first = result.steps[0]
            cost = max(0.0, float(first["cost_usd"]) - float(result.estimate.get("cost_usd", 0.0)))
            self.bandit.update(feats, rung, is_correct(first["answer"], gold, aliases, answer_type), cost)
        if cache is not None:
            try:
                cache.store(query, result, has_image)
            except Exception:  # noqa: BLE001 - a cache write must never fail a query
                pass
        return result

    def _semantic_cache(self, use: Optional[bool]):
        """The semantic cache for this configuration, or None when it is off (by config or by the caller)."""
        if use is False or (use is None and not self.cfg.semantic_cache.enabled):
            return None
        from components.semantic_cache import SemanticCache, semantic_cache_for

        if not hasattr(self, "_sem_cache"):
            if self.cfg.semantic_cache.enabled:
                self._sem_cache = semantic_cache_for(self.cfg)
            else:                                   # off in config, asked for explicitly by the caller
                try:
                    self._sem_cache = SemanticCache(self.cfg)
                except Exception:  # noqa: BLE001
                    self._sem_cache = None
        return self._sem_cache

    def _from_cache(self, query, hit, heur, t0, log, gold, aliases, answer_type) -> NeuroRouteResult:
        """A semantic-cache hit as a result: the cached answer, cost 0, no steps."""
        thr = self.policy.threshold(hit.risk_tier)
        reason = (f"Answered from the semantic cache: {hit.similarity:.1%} similar to an earlier question "
                  f"(\"{hit.cached_query}\") with the same numbers and key words, and low risk. "
                  f"No model was called; the original answer cost ${hit.original_cost_usd:.5f}.")
        stop = {"step": 0, "escalate": False, "from_tier": "semantic_cache", "to_tier": None, "trigger": "cache_hit",
                "stop_reason": "cache_hit", "reason": reason, "confidence": hit.confidence, "threshold": thr,
                "risk": hit.risk, "risk_tier": hit.risk_tier, "expected_cost_usd": 0.0, "expected_latency_ms": 0.0,
                "expected_source": "", "skipped_tier": None}
        lookup_ms = round((time.perf_counter() - t0) * 1000, 2)
        result = NeuroRouteResult(
            query_id=uuid.uuid4().hex[:12], query=query, answer=hit.answer, confidence=hit.confidence, threshold=thr,
            met_threshold=True, status="answered", needs_human_review=False, budget_exhausted=False,
            stop_reason=reason, risk=hit.risk, risk_tier=hit.risk_tier, risk_category=hit.risk_category,
            final_tier="semantic_cache", answer_step=0, escalated=False, escalations=[stop], steps=[],
            total_cost_usd=0.0, total_latency_ms=lookup_ms, wall_ms=lookup_ms, path=["semantic_cache"],
            models_used=[], trace=[],
            estimate={"risk": heur.risk, "risk_category": heur.risk_category, "difficulty": heur.difficulty,
                      "source": "heuristic (free): the cache is checked before any model call"},
            budget={}, thresholds_used=dict(self.cfg.thresholds.accept), simulated=self.cfg.mode == "mock",
            cache_hit={**hit.to_dict(), "reason": reason})
        self._emit(type="finished", status=result.status)
        if log:
            rec = self.logger.log_result(result, gold, aliases, result.thresholds_used, answer_type)
            result.correct = rec["correct"]
        elif gold is not None:
            from eval.scoring import is_correct

            result.correct = is_correct(result.answer, gold, aliases, answer_type)
        return result

    def _route(self, query: str, has_image: bool, log: bool, gold: Optional[str], aliases: Optional[list],
               answer_type: Optional[str], image_path: Optional[str], max_cost_usd: Optional[float],
               max_latency_ms: Optional[float]) -> NeuroRouteResult:
        """The routed run: estimator → graph → executor → confidence → escalation."""
        att = {"image_path": str(image_path)} if image_path else None
        t0 = time.perf_counter()
        qid = uuid.uuid4().hex[:12]
        thresholds_used = dict(self.cfg.thresholds.accept)
        self._emit(type="stage", stage="estimating")
        est = self.estimator.estimate(query, has_image)
        self._emit(type="stage", stage="building_graph")
        if not self.cfg.ablation.risk_estimator:          # ablation: the router is blind to risk
            est.risk, est.risk_category = 0.0, "none"
        chosen = self.tier_chooser(query, est) if self.tier_chooser is not None else None
        self._bandit_pick = None
        if chosen is None and self.bandit is not None:     # the bandit picks the first rung (and learns, see run)
            from eval.tier_outcomes import features, rule_rung

            feats = features(est, query, rule_rung(self, query, est))
            chosen = self.bandit.choose(feats)
            self._bandit_pick = (feats, chosen)
        if chosen is not None:                             # a learned router picked the first rung
            graph = self.builder.build_tier(query, est, chosen, has_image)
            graph.budget = assign_budget(est.difficulty, est.risk, est.risk_tier, graph.expected_cost_usd,
                                         graph.expected_latency_ms, self.cfg).to_dict()
        elif self.cfg.ablation.graph_builder:
            graph = self.builder.build(query, est, has_image)
        else:                                              # ablation: one fixed ladder for every query
            est = self._fixed_ladder_estimate(est)
            graph = self.builder.build_tier(query, est, self.cfg.escalation.ladder[0], has_image)
            graph.budget = assign_budget(est.difficulty, est.risk, est.risk_tier, graph.expected_cost_usd,
                                         graph.expected_latency_ms, self.cfg).to_dict()
        tier = self.builder.tier_of(graph)
        planned = self._plan_high_risk(query, est, graph, tier, has_image)
        jump = None
        if planned is not None:
            jump = {"from_tier": tier, "to_tier": planned[1], "reason": planned[0].notes[-1]}
            graph, tier = planned
        budget = Budget.from_dict(graph.budget).apply_caps(max_cost_usd, max_latency_ms)
        notes: list[str] = []
        if budget.capped:                                  # the caller's caps may not leave room for the plan
            fit = self._affordable_first(query, est, graph, tier, budget, has_image, notes)
            if fit is None:
                return self._stopped_before_start(qid, query, est, graph, tier, budget, notes, thresholds_used, t0,
                                                  jump, log, gold, aliases, answer_type)
            graph, tier = fit

        steps: list[tuple[str, ExecutionGraph, ExecutionResult]] = []
        decisions = []
        prior: dict = {}
        self._emit(type="attempt", step=0, tier=tier, graph=graph.to_dict())
        self._emit(type="stage", stage="executing", step=0, tier=tier)
        res = self.executor.run(graph, qid, log=False, budget=budget, step=0, attachments=att)
        steps.append((tier, graph, res))
        prior = self._prior(graph, prior)

        while True:
            dec, nxt = self.policy.decide(query=query, estimate=est, tier=tier, confidence=res.confidence,
                                          budget=budget, steps_done=len(steps) - 1,
                                          budget_exhausted=res.budget_exhausted, prior=prior, has_image=has_image)
            decisions.append(dec.to_dict())
            self._emit(type="decision", **dec.to_dict())
            if not dec.escalate:
                break
            budget.escalations += 1
            nxt.budget = budget.to_dict()
            tier = dec.to_tier
            self._emit(type="attempt", step=len(steps), tier=tier, graph=nxt.to_dict())
            self._emit(type="stage", stage="executing", step=len(steps), tier=tier)
            res = self.executor.run(nxt, qid, log=False, budget=budget, prior=prior, charge_estimator=False,
                                    step=len(steps), start_ms=res.total_latency_ms, start_usd=res.total_cost_usd,
                                    attachments=att)
            steps.append((tier, nxt, res))
            prior = self._prior(nxt, prior)

        # ---- final answer
        answered = [(i, r) for i, (_, _, r) in enumerate(steps) if r.answer]
        if not answered:
            pick = len(steps) - 1
        elif self.cfg.escalation.final_answer == "last" or not self.cfg.ablation.confidence_check:
            pick = answered[-1][0]
        else:
            pick = max(answered, key=lambda x: (x[1].confidence, x[0]))[0]
        final_tier, _, final = steps[pick]
        last = steps[-1][2]
        thr = self.policy.threshold(est.risk_tier)
        exhausted = any(r.budget_exhausted for _, _, r in steps) or decisions[-1]["stop_reason"] == "budget_exhausted"
        met = final.confidence >= thr
        review = self.policy.review_exit(estimate=est, answer=final.answer, confidence=final.confidence,
                                         tier=final_tier, attempts=len(steps),
                                         stop_reason=decisions[-1]["stop_reason"],
                                         confidence_detail=final.confidence_detail)
        for d in decisions:
            if d.get("skipped_tier"):
                notes.append(f"Escalation {d['step']}: '{d['skipped_tier']}' did not fit the budget, so it went to "
                             f"'{d['to_tier']}' instead.")
            if d.get("stop_reason") == "budget_limited":
                n = d["step"]
                notes.append(f"Stopped after {n} attempt{'s' if n != 1 else ''}: {d['reason']}.")
        if budget.capped and any(r.budget_exhausted for _, _, r in steps) and not any("Stopped" in n for n in notes):
            notes.append("The cap stopped a step inside an attempt before it could run"
                         + (f" ({budget.stopped})." if budget.stopped else "."))
        esc_cfg, ladder = self.cfg.escalation, list(self.cfg.escalation.ladder)
        if (notes and est.risk_tier == "high" and esc_cfg.escalate_high_risk_always and final_tier in ladder
                and ladder.index(final_tier) < ladder.index(esc_cfg.high_risk_min_tier)):
            notes.append(f"This is a high-risk question: the rule is to answer it with '{esc_cfg.high_risk_min_tier}', "
                         f"but the cap kept it at '{final_tier}', so the answer has not been cross-checked the way "
                         "high-risk answers normally are.")
        limited = bool(notes)
        status = (("budget_limited" if limited else "failed") if not final.answer else "answered" if met else
                  review["status"] if review else
                  "budget_limited" if limited else "budget_exhausted" if exhausted else "low_confidence")
        trace = [asdict(t) for _, _, r in steps for t in r.trace]
        err = next((t.get("error") for t in trace if status == "failed" and t.get("error")), None)  # say why: 401, timeout
        if status == "failed" and not err and "llm unavailable:" in str(est.reasoning):   # the estimator's call ate the time
            err = "the risk estimator's model call: " + str(est.reasoning).split("llm unavailable:", 1)[1].strip()
        result = NeuroRouteResult(
            query_id=qid, query=query, answer=final.answer, confidence=final.confidence, threshold=thr,
            met_threshold=met, status=status, needs_human_review=review is not None, budget_exhausted=exhausted,
            stop_reason=(f"Every model call failed ({err}). " if err else "") + decisions[-1]["reason"], risk=est.risk, risk_tier=est.risk_tier,
            risk_category=est.risk_category, final_tier=final_tier, answer_step=pick,
            escalated=len(steps) > 1, escalations=decisions,
            steps=[{"step": i, "tier": t, "signature": g.signature, "answer": r.answer,
                    "confidence": r.confidence, "status": r.status, "cost_usd": round(r.total_cost_usd - (
                        steps[i - 1][2].total_cost_usd if i else 0.0), 8),
                    "latency_ms": round(r.total_latency_ms - (steps[i - 1][2].total_latency_ms if i else 0.0), 2),
                    "budget_exhausted": r.budget_exhausted} for i, (t, g, r) in enumerate(steps)],
            total_cost_usd=last.total_cost_usd, total_latency_ms=last.total_latency_ms,
            wall_ms=round((time.perf_counter() - t0) * 1000, 2),
            path=[c for _, _, r in steps for c in r.path],
            models_used=list(dict.fromkeys(m for _, _, r in steps for m in r.models_used)),
            trace=trace, estimate={k: v for k, v in est.to_dict().items() if k not in ("heuristic", "llm")},
            budget=budget.to_dict(), confidence_detail=final.confidence_detail,
            graphs=[g.to_dict() for _, g, _ in steps], thresholds_used=thresholds_used,
            simulated=self.cfg.mode == "mock", planned_jump=jump, review=review, budget_limited=limited,
            budget_notes=notes)
        self._emit(type="finished", status=result.status)
        if log:
            rec = self.logger.log_result(result, gold, aliases, thresholds_used, answer_type)
            result.correct = rec["correct"]
            if gold is not None and self.cfg.optimizer.enabled:
                upd = self.optimizer.maybe_update()
                result.optimizer_update = [asdict(u) for u in upd] if upd else None
        elif gold is not None:
            from eval.scoring import is_correct

            result.correct = is_correct(result.answer, gold, aliases, answer_type)
        return result


_DEFAULT: Optional[NeuroRoute] = None


def neuroroute(query: str, has_image: bool = False, *, gold: Optional[str] = None, answer_type: Optional[str] = None,
               cfg: Optional[Config] = None, components: Optional[dict] = None, log: bool = True,
               max_cost_usd: Optional[float] = None, max_latency_ms: Optional[float] = None,
               use_semantic_cache: Optional[bool] = None) -> NeuroRouteResult:
    """estimator → graph → executor → confidence → escalation, with one shared budget and a full trace.
    Pass ``gold`` (the correct answer) to log correctness and feed the threshold optimizer.
    ``max_cost_usd`` / ``max_latency_ms`` cap this query's spend: attempts that wouldn't fit are replaced by the most
    capable tier that does, or the query stops; ``result.budget_limited`` and ``result.budget_notes`` say what changed."""
    global _DEFAULT
    caps = {"max_cost_usd": max_cost_usd, "max_latency_ms": max_latency_ms, "use_semantic_cache": use_semantic_cache}
    if cfg is not None or components is not None:
        return NeuroRoute(cfg, components).run(query, has_image, log, gold, answer_type=answer_type, **caps)
    if _DEFAULT is None:
        _DEFAULT = NeuroRoute()
    return _DEFAULT.run(query, has_image, log, gold, answer_type=answer_type, **caps)
