"""Executor: runs an execution graph, passes outputs forward, enforces the budget, traces everything.

    result = Executor().run(graph)          # graph from router/graph_builder.py
    result.answer, result.budget_exhausted, result.trace
    result.to_dict()                        # JSON-serialisable, for the dashboard and logs

How it runs
  * Stages come from the graph's dependency levels. Nodes in one stage don't depend on each
    other and run in parallel threads (``parallel=False`` runs them strictly one by one).
  * Outputs flow forward. Each node gets a context built from the nodes it depends on:
      rag         -> context["chunks"]           (retrieved chunks)
      calculator  -> context["calculation"]      ({"expression", "value"})
      answer      -> context["answer"]           (the answer the verifier checks)
      second opinion -> context["other_answers"] (shown to the verifier)
  * Budget (router/budget.py). Before a node starts, its expected cost and latency are
    checked. If a stage doesn't fit, its nodes are admitted by priority
    (answer > context/tool > second opinion > verify) while they fit, and the rest are skipped.
    After each stage the actual spend is charged; an overrun is also a hard stop. Provider
    timeouts are clamped to the time left. The estimator's own cost and latency are charged first.
  * On a budget stop the executor returns the best answer so far with ``budget_exhausted=True``,
    and the remaining nodes appear in the trace as ``skipped``.
  * A node that fails (``metadata.error``) doesn't crash the run. Dependents still run with
    whatever context exists; a verifier with nothing to check is skipped.

Answer selection here is provisional (verifier-approved > agreement > higher self-confidence,
large over small). confidence.py replaces it via the ``selector`` hook in the next step.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from components import build_components
from confidence import ConfidenceScorer, select_answer
from config import CONFIG, Config
from logger import RunLogger
from router.budget import Budget
from router.graph_builder import ExecutionGraph, GraphNode

PRIORITY = {"answer": 0, "context": 1, "tool": 1, "second_opinion": 2, "verify": 3}
ANSWER_ROLES = ("answer", "second_opinion")
TIER = {"large_llm": 3, "medium_llm": 2, "small_llm": 1}


@dataclass
class NodeTrace:
    node_id: str
    component: str
    role: str
    stage: int
    status: str                       # ok | error | skipped | reused
    reason: str = ""                  # why the graph planned this node
    skip_reason: str = ""
    depends_on: list = field(default_factory=list)
    context_keys: list = field(default_factory=list)    # what flowed in from dependencies
    answer: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    expected_ms: float = 0.0
    expected_usd: float = 0.0
    cumulative_cost_usd: float = 0.0
    cumulative_latency_ms: float = 0.0
    started_at_ms: float = 0.0        # offset from query start, on the accounted timeline
    logprobs: Optional[dict] = None
    metadata: dict = field(default_factory=dict)
    error: Optional[str] = None
    step: int = 0                     # escalation step this node ran in (0 = initial graph)


@dataclass
class ExecutionResult:
    query_id: str
    query: str
    answer: str
    answer_node: Optional[str]
    selection_reason: str
    confidence: float                 # provisional until confidence.py
    confidence_source: str
    status: str                       # completed | budget_exhausted | failed
    budget_exhausted: bool
    stop_reason: str
    total_cost_usd: float
    total_latency_ms: float           # accounted: estimator + sum of stage critical paths
    wall_ms: float                    # real elapsed time in this process
    path: list
    models_used: list
    trace: list
    budget: dict
    graph: dict
    estimate: dict
    escalated: bool = False
    escalation_steps: list = field(default_factory=list)
    confidence_detail: Optional[dict] = None      # individual signals + final score (confidence.py)
    candidates: dict = field(default_factory=dict)  # cheap confidence of every answer candidate

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view of the run, including the per-node trace."""
        d = asdict(self)
        d["trace"] = [asdict(t) if isinstance(t, NodeTrace) else t for t in self.trace]
        return d

    def log_record(self) -> dict:
        """The record written to logs/runs.jsonl."""
        return {
            "query_id": self.query_id, "timestamp": time.time(), "query": self.query, "answer": self.answer,
            "path": self.path, "models_used": self.models_used, "confidence": round(self.confidence, 4),
            "confidence_source": self.confidence_source, "latency_ms": round(self.total_latency_ms, 1),
            "cost_usd": self.total_cost_usd, "escalated": self.escalated, "escalation_steps": self.escalation_steps,
            "status": self.status, "budget_exhausted": self.budget_exhausted, "stop_reason": self.stop_reason,
            "confidence_signals": {k: v.get("value") for k, v in (self.confidence_detail or {}).get("signals", {}).items()},
            "self_consistency_computed": (self.confidence_detail or {}).get("self_consistency_computed", False),
            "risk": self.graph.get("risk_tier"), "pattern": self.graph.get("pattern"),
            "signature": self.graph.get("signature"), "estimate": self.estimate, "budget": self.budget,
            "trace": [{k: v for k, v in asdict(t).items() if k != "metadata"} for t in self.trace],
        }


def _norm(s: str) -> str:
    return re.sub(r"[^\w.%$]+", " ", str(s).lower()).strip()


def _agree(a: str, b: str) -> bool:
    x, y = _norm(a), _norm(b)
    return bool(x and y) and (x == y or (min(len(x), len(y)) >= 2 and (x in y or y in x)))


def provisional_select(traces: list[NodeTrace]) -> tuple[Optional[NodeTrace], str, float, str]:
    """Pick the best answer so far. Returns (node, reason, confidence, confidence_source)."""
    answers = [t for t in traces if t.role in ANSWER_ROLES and t.status == "ok" and t.answer
               and not re.search(r"\b(don'?t know|unknown)\b", t.answer.lower())]
    if not answers:
        answers = [t for t in traces if t.role in ANSWER_ROLES and t.status == "ok" and t.answer]
    if not answers:
        return None, "no answer was produced", 0.0, "none"
    ver = next((t for t in traces if t.role == "verify" and t.status == "ok"), None)
    if ver is not None:
        verdict, score = ver.metadata.get("verdict"), float(ver.metadata.get("score", 0.0))
        checked = ver.metadata.get("verified_answer", "")
        target = next((a for a in answers if a.answer == checked), None)
        if verdict == "correct" and target is not None:
            return target, f"verifier approved ({score:.2f})", score, "verifier"
        if verdict == "incorrect":
            others = [a for a in answers if not _agree(a.answer, checked)]
            if others:
                best = max(others, key=lambda a: (TIER.get(a.component, 0), a.metadata.get("self_confidence", 0)))
                return best, "verifier rejected the primary answer; using the other model's answer", \
                    1 - score if score < 0.5 else 0.5, "verifier"
    if len(answers) >= 2 and _agree(answers[0].answer, answers[1].answer):
        a = max(answers, key=lambda t: TIER.get(t.component, 0))
        conf = max(float(x.metadata.get("self_confidence", 0.5)) for x in answers)
        return a, "two models agree", conf, "agreement"
    best = max(answers, key=lambda t: (TIER.get(t.component, 0), float(t.metadata.get("self_confidence", 0.0))))
    return best, "highest-tier answer", float(best.metadata.get("self_confidence", 0.5)), "self_confidence"


class Executor:
    def __init__(self, cfg: Optional[Config] = None, components: Optional[dict] = None, parallel: bool = True,
                 logger: Optional[RunLogger] = None, selector: Optional[Callable] = None,
                 scorer: Optional[ConfidenceScorer] = None):
        self.cfg = cfg or CONFIG
        self.components = components if components is not None else build_components(self.cfg)
        self.parallel = parallel
        self.logger = logger
        self.selector = selector                     # legacy hook: f(traces) -> (node, reason, conf, source)
        self.scorer = scorer or ConfidenceScorer(self.cfg, self.components)
        # progress hook for live views: called with {"type": "node", "step", "node_id", "state", ...} as each node
        # starts (running) and ends (done | error | reused | skipped). A failing listener never breaks a query.
        self.on_event: Optional[Callable[[dict], None]] = None

    def _emit(self, **event: Any) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 - the UI must never break routing
                pass

    # --------------------------------------------------------- context flow
    @staticmethod
    def _context_for(node: GraphNode, results: dict[str, dict], nodes: dict[str, GraphNode]) -> dict:
        ctx: dict = dict(node.params)
        for dep in node.depends_on:
            r = results.get(dep)
            if r is None:
                continue
            comp = nodes[dep].component
            if comp in ("rag", "vision") and r["metadata"].get("chunks"):
                ctx["chunks"] = ctx.get("chunks", []) + r["metadata"]["chunks"]
            elif comp == "calculator" and r["answer"]:
                ctx["calculation"] = {"expression": r["metadata"].get("expression"), "value": r["answer"]}
            elif nodes[dep].role == "answer" and r["answer"]:
                ctx["answer"] = r["answer"]
            elif nodes[dep].role == "second_opinion" and r["answer"]:
                ctx.setdefault("other_answers", []).append(r["answer"])
        if node.role == "verify" and "answer" not in ctx and ctx.get("other_answers"):
            ctx["answer"] = ctx["other_answers"].pop(0)        # primary failed: verify the second opinion
        return ctx

    def _call(self, node: GraphNode, query: str, ctx: dict) -> dict:
        comp = self.components.get(node.component)
        if comp is None:
            from components.base import make_result

            return make_result(node.component, error=f"component '{node.component}' is not available")
        return comp.run(query, ctx)

    # ------------------------------------------------------------------ run
    def run(self, graph: ExecutionGraph, query_id: Optional[str] = None, log: bool = True, *,
            budget: Optional[Budget] = None, prior: Optional[dict] = None, charge_estimator: bool = True,
            step: int = 0, start_ms: float = 0.0, start_usd: float = 0.0,
            attachments: Optional[dict] = None) -> ExecutionResult:
        """Run one graph.

        For escalation (pipeline.neuroroute), pass the query's shared ``budget``; ``prior`` (node id ->
        {"component", "params", "result"} from earlier steps) to reuse context already fetched;
        ``charge_estimator=False`` after the first step; ``step`` to label the trace; and
        ``start_ms`` / ``start_usd`` so cumulative figures are query-level; ``attachments`` (e.g.
        {"image_path": ...}) are added to every node's context.
        """
        t_wall = time.perf_counter()
        nodes = graph.node_map
        budget = budget if budget is not None else Budget.from_dict(graph.budget)
        prior = prior or {}
        results: dict[str, dict] = {}
        contexts: dict[str, dict] = {}
        traces: list[NodeTrace] = []
        stop_reason, exhausted = "", False
        self.last_results = results          # exposed so callers can reuse results on escalation
        self.last_contexts = contexts

        cum_ms, cum_usd = start_ms, start_usd
        if charge_estimator:   # the estimator already ran: its spend counts against this query
            est_ms, est_usd = float(graph.estimate.get("latency_ms", 0.0)), float(graph.estimate.get("cost_usd", 0.0))
            budget.charge({"latency_ms": est_ms, "cost_usd": est_usd, "metadata": {}}, label="estimator")
            cum_ms, cum_usd = cum_ms + est_ms, cum_usd + est_usd

        stages = graph.stages
        for si, stage in enumerate(stages):
            if exhausted:
                for nid in stage:
                    n = nodes[nid]
                    traces.append(NodeTrace(nid, n.component, n.role, si, "skipped", n.reason, stop_reason,
                                            list(n.depends_on), expected_ms=n.expected_ms, expected_usd=n.expected_usd,
                                            cumulative_cost_usd=cum_usd, cumulative_latency_ms=cum_ms))
                    self._emit(type="node", step=step, node_id=nid, state="skipped")
                continue

            # ---- reuse nodes already run in an earlier escalation step: same component + params, and
            #      (for answers) every input was itself reused, so the call would see identical context
            for nid in list(stage):
                p = prior.get(nid)
                n = nodes[nid]
                deps_reused = all(any(t.node_id == d and t.status == "reused" for t in traces) for d in n.depends_on)
                if p and p["component"] == n.component and p["params"] == n.params and (
                        n.role in ("context", "tool") or (n.role in ANSWER_ROLES and deps_reused)):
                    results[nid] = p["result"]
                    contexts[nid] = dict(p.get("context") or {})
                    traces.append(NodeTrace(nid, n.component, n.role, si, "reused", n.reason,
                                            "reused from an earlier step (no extra cost)", list(n.depends_on),
                                            answer=p["result"]["answer"], cumulative_cost_usd=round(cum_usd, 8),
                                            cumulative_latency_ms=round(cum_ms, 2), started_at_ms=round(cum_ms, 2),
                                            logprobs=p["result"].get("logprobs"), metadata=dict(p["result"]["metadata"])))
                    self._emit(type="node", step=step, node_id=nid, state="reused")
            stage = [nid for nid in stage if nid not in results]
            if not stage:
                continue

            # ---- admit nodes that fit the budget (by priority), skip the rest
            admitted, skipped = [], []
            stage_ms, stage_usd = 0.0, 0.0
            for nid in sorted(stage, key=lambda i: PRIORITY.get(nodes[i].role, 9)):
                n = nodes[nid]
                ctx_probe = self._context_for(n, results, nodes)
                if n.role == "verify" and not ctx_probe.get("answer"):
                    skipped.append((nid, "nothing to verify: no answer was produced"))
                    continue
                d = budget.check(max(stage_ms, n.expected_ms), stage_usd + n.expected_usd)
                if d.stop:
                    skipped.append((nid, f"budget: {d.reason}"))
                    exhausted, stop_reason = True, d.reason
                    continue
                admitted.append(nid)
                stage_ms, stage_usd = max(stage_ms, n.expected_ms), stage_usd + n.expected_usd

            # ---- run admitted nodes (in parallel when there are several)
            timeout_s = budget.time_left_ms() / 1000
            ctxs = {nid: {**(attachments or {}), **self._context_for(nodes[nid], results, nodes), "timeout_s": timeout_s}
                    for nid in admitted}
            contexts.update(ctxs)
            for nid in admitted:
                self._emit(type="node", step=step, node_id=nid, state="running")
            if self.parallel and len(admitted) > 1:
                with ThreadPoolExecutor(max_workers=len(admitted)) as pool:
                    outs = dict(zip(admitted, pool.map(lambda i: self._call(nodes[i], graph.query, ctxs[i]), admitted)))
            else:
                outs = {nid: self._call(nodes[nid], graph.query, ctxs[nid]) for nid in admitted}

            # ---- account: costs add up, latency of a parallel stage is its slowest node
            start_ms = cum_ms
            slowest = max((outs[n]["latency_ms"] for n in admitted), default=0.0)
            for nid in admitted:
                n, r = nodes[nid], outs[nid]
                results[nid] = r
                cum_usd += r["cost_usd"]
                err = r["metadata"].get("error")
                meta = dict(r["metadata"])
                if "chunks" in meta:   # keep traces light: chunk previews only
                    meta["chunks"] = [{"source": c["source"], "similarity": c["similarity"], "text": c["text"][:160]}
                                      for c in meta["chunks"]]
                meta.pop("raw_text", None)
                traces.append(NodeTrace(
                    nid, n.component, n.role, si, "error" if err else "ok", n.reason, "", list(n.depends_on),
                    sorted(k for k in ctxs[nid] if k not in ("timeout_s", "top_k", "multi_hop", "extraction")),
                    r["answer"], r["latency_ms"], r["cost_usd"], r["input_tokens"], r["output_tokens"],
                    n.expected_ms, n.expected_usd, round(cum_usd, 8), round(start_ms + r["latency_ms"], 2),
                    round(start_ms, 2), r.get("logprobs"), meta, err))
                budget.charge(r, label=nid, wall_ms=slowest if nid == admitted[0] else 0.0)
                self._emit(type="node", step=step, node_id=nid, state="error" if err else "done",
                           latency_ms=r["latency_ms"], cost_usd=r["cost_usd"], answer=r["answer"])
            cum_ms = start_ms + slowest
            for nid, why in skipped:
                n = nodes[nid]
                traces.append(NodeTrace(nid, n.component, n.role, si, "skipped", n.reason, why, list(n.depends_on),
                                        expected_ms=n.expected_ms, expected_usd=n.expected_usd,
                                        cumulative_cost_usd=round(cum_usd, 8), cumulative_latency_ms=round(cum_ms, 2)))
                self._emit(type="node", step=step, node_id=nid, state="skipped")
            if budget.stopped and not exhausted:     # a step overran after the fact
                exhausted, stop_reason = True, budget.stopped

        detail, cands = None, {}
        if self.selector is not None:
            best, why, conf, conf_src = self.selector(traces)
        else:
            # confidence.py: cheap signals for every candidate, self-consistency on the best one only if needed
            # always pass the budget: once it is exhausted, budget.check refuses self-consistency's extra samples
            # (passing None would mean "no limit" and let them run past the cap)
            self._emit(type="stage", stage="checking_confidence", step=step)
            sel = select_answer(self.scorer, graph.query, traces, contexts, budget)
            best = next((t for t in traces if t.node_id == sel.node_id), None)
            why, conf, cands = sel.reason, sel.confidence, sel.candidates
            detail = sel.result.to_dict() if sel.result else None
            conf_src = "confidence.py" + (" + self-consistency" if sel.result and sel.result.self_consistency_computed else "")
            if sel.result and sel.result.self_consistency_computed:
                start_ms = cum_ms
                cum_usd += sel.extra_cost_usd
                cum_ms += sel.extra_latency_ms
                budget.charge({"latency_ms": sel.extra_latency_ms, "cost_usd": sel.extra_cost_usd, "metadata": {}},
                              label="self_consistency")
                sc = sel.result.signals["self_consistency"]
                traces.append(NodeTrace(
                    "self_consistency", best.component if best else "?", "confidence", len(stages), "ok",
                    sel.result.reason, "", [sel.node_id], ["temperature"], f"agreement {sc.value}",
                    sel.extra_latency_ms, sel.extra_cost_usd, 0, 0, 0.0, 0.0, round(cum_usd, 8), round(cum_ms, 2),
                    round(start_ms, 2), None, {"samples": sel.result.samples, "detail": sc.detail}))
        for t in traces:
            t.step = step
        ran = [t for t in traces if t.status not in ("skipped", "reused") and t.role != "confidence"]
        status = "budget_exhausted" if exhausted else ("completed" if best is not None else "failed")
        res = ExecutionResult(
            query_id=query_id or f"q{int(time.time() * 1000) % 10**10}", query=graph.query,
            answer=best.answer if best else "", answer_node=best.node_id if best else None, selection_reason=why,
            confidence=conf, confidence_source=conf_src, status=status, budget_exhausted=exhausted,
            stop_reason=stop_reason or ("plan complete" if best else "no answer produced"),
            total_cost_usd=round(cum_usd, 8), total_latency_ms=round(cum_ms, 2),
            wall_ms=round((time.perf_counter() - t_wall) * 1000, 2),
            path=[t.component for t in ran],
            models_used=list(dict.fromkeys(t.metadata.get("model") for t in ran if t.metadata.get("model"))),
            trace=traces, budget=budget.to_dict(),
            graph={k: v for k, v in graph.to_dict().items() if k not in ("estimate", "budget")},
            estimate=graph.estimate, confidence_detail=detail, candidates=cands)
        if log:
            (self.logger or RunLogger(self.cfg.log_path)).log(res.log_record())
        return res
