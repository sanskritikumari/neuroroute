"""The four systems compared in the benchmark, behind one interface: ``system.run(query) -> dict``.

    always_small       small_llm on every query                            (cheapest fixed pipeline)
    always_large       large_llm on every query                            (the quality baseline)
    fixed_rag_medium   rag (single hop) → medium_llm on every query         (a typical static RAG stack)
    fixed_rag_large    rag (single hop) → large_llm on every query          (static RAG with the strong model)
    kitchen_sink       rag (2-hop) + calculator → large_llm → verifier      (every component on every query)
    neuroroute         estimator → graph → executor → confidence → escalation (this project)
    learned_router     estimator → the rung a model trained on dev outcomes picks, one shot (router/learned.py)
    neuroroute_learned NeuroRoute with the learned router choosing the first rung; escalation as usual

The fixed systems run through the same Executor as NeuroRoute, so latency and cost are
measured identically. They have no estimator, no escalation and no self-consistency (they
are fixed pipelines); NeuroRoute runs with thresholds frozen and the optimizer off.

Each run returns a flat dict:
    answer, cost_usd, latency_ms, path, models_used, escalated, n_escalations, first_tier, final_tier,
    cheap_path (the final answer came from the small model), router_cost_usd / router_latency_ms
    (estimator overhead; 0 for fixed systems), selfcons_cost_usd, status, error
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Callable, Optional

from components.rag import RAG_VERSION, resolved_backend
from config import TUNABLE, Config, get_param
from executor import Executor, provisional_select
from router.graph_builder import ExecutionGraph, GraphNode

if False:  # typing only
    from router.learned import LearnedRouter  # noqa: F401

SYSTEMS = ("always_small", "always_large", "fixed_rag_medium", "neuroroute")
# every system build_systems knows (pass any subset with run_benchmark.py --systems)
ALL_FIXED = ("always_small", "always_large", "fixed_rag_medium", "fixed_rag_large", "kitchen_sink")
# the learned router (router/learned.py; train with scripts/train_learned_router.py)
LEARNED = ("learned_router", "neuroroute_learned")
# NeuroRoute with one stage switched off (config.AblationConfig); run with run_benchmark.py --ablations
ABLATIONS = {
    "neuroroute_no_confidence": {"confidence_check": False},
    "neuroroute_no_escalation": {"escalation": False},
    "neuroroute_no_risk": {"risk_estimator": False},
    "neuroroute_no_graph": {"graph_builder": False},
}
UNLIMITED = {"max_cost_usd": 10.0, "max_latency_ms": 1e8, "max_escalation_steps": 0, "risk_tier": "low",
             "rationale": ["fixed pipeline: no budget limits"], "absolute_max_cost_usd": 10.0,
             "absolute_max_latency_ms": 1e8}


from components.simulator import SIMULATOR_VERSION  # noqa: E402,F401  (re-exported; bump it there when the simulator changes)


def sim_fingerprint(cfg: Config) -> Optional[list]:
    """Mock-mode results depend on the simulator too: its version, parameters and reference pool."""
    from components.simulator import fingerprint

    return fingerprint(cfg) if cfg.mode == "mock" else None


def fixed_fingerprint(name: str, cfg: Config) -> dict:
    """Cache identity of a fixed system: anything that can change its answer (also used by the app to find a
    benchmark result for the same query)."""
    roles = {"always_small": ["small"], "always_large": ["large"], "fixed_rag_medium": ["medium"],
             "fixed_rag_large": ["large"], "kitchen_sink": ["large", "verifier", "extractor"]}[name]
    return {"system": name, "mode": cfg.mode, "models": {r: [cfg.spec(r).provider, cfg.spec(r).model] for r in roles},
            "rag": [cfg.rag.top_k, cfg.rag.collection, RAG_VERSION, resolved_backend(cfg)]
            if name in ("fixed_rag_medium", "fixed_rag_large", "kitchen_sink") else None,
            "sim": sim_fingerprint(cfg)}


class FixedSystem:
    """A fixed pipeline: the same graph for every query."""

    def __init__(self, name: str, cfg: Config, components: dict, nodes_fn: Callable[[], list[GraphNode]]):
        self.name, self.cfg, self.nodes_fn = name, cfg, nodes_fn
        # fixed pipelines take the first answer as-is: no self-consistency sampling
        self.executor = Executor(cfg, components, selector=provisional_select)

    def fingerprint(self) -> dict:
        """Everything that can change this system's answers (the benchmark cache key)."""
        return fixed_fingerprint(self.name, self.cfg)

    def run(self, query: str) -> dict:
        """Run the fixed graph on one query; returns the flat benchmark record."""
        g = ExecutionGraph(query, self.name, self.nodes_fn(), "low", 0.0, dict(UNLIMITED),
                           {"latency_ms": 0.0, "cost_usd": 0.0}, [], [])
        r = self.executor.run(g, log=False)
        model_node = next((t for t in r.trace if t.role == "answer"), None)
        err = next((t.error for t in r.trace if t.error), None)
        tier = {"small_llm": "small", "medium_llm": "rag_medium", "large_llm": "large"}.get(
            model_node.component if model_node else "", "?")
        return {"answer": r.answer, "cost_usd": r.total_cost_usd, "latency_ms": r.total_latency_ms, "path": r.path,
                "models_used": r.models_used, "escalated": False, "n_escalations": 0, "first_tier": tier,
                "final_tier": tier, "cheap_path": tier == "small", "router_cost_usd": 0.0, "router_latency_ms": 0.0,
                "selfcons_cost_usd": 0.0, "status": r.status, "error": err}


class NeuroRouteSystem:
    def __init__(self, cfg: Config, components: dict, name: str = "neuroroute", ablation: Optional[dict] = None):
        from pipeline import NeuroRoute

        self.name = name
        self.cfg = copy.deepcopy(cfg)
        # frozen and leak-free: no online learning, and no thresholds learned online from other data; only the
        # defaults + data/tuned.json (tuned on the dev split) apply
        self.cfg.optimizer = replace(self.cfg.optimizer, enabled=False, load_learned=False)
        # no semantic cache: every benchmark query is routed, so repeats and ablations measure the router itself
        self.cfg.semantic_cache = replace(self.cfg.semantic_cache, enabled=False)
        if ablation:
            self.cfg.ablation = replace(self.cfg.ablation, **ablation)
        self.nr = NeuroRoute(self.cfg, components)
        self.thresholds = dict(self.cfg.thresholds.accept)                # after any learned thresholds load

    def fingerprint(self) -> dict:
        """Everything that can change NeuroRoute's answers: models, thresholds, gates, ablations, simulator."""
        c = self.cfg
        return {"system": self.name, "mode": c.mode,
                "models": {r: [c.spec(r).provider, c.spec(r).model] for r in
                           ("small", "medium", "large", "verifier", "estimator", "extractor")},
                "thresholds": self.thresholds, "estimator_llm": c.estimator_cfg.call_llm,
                "selfcons": [c.confidence.self_consistency_mode, c.confidence.n_samples],
                "escalation": [list(c.escalation.ladder), c.escalation.escalate_high_risk_always,
                               c.escalation.high_risk_min_tier, c.escalation.high_risk_direct,
                               c.escalation.risk_gate], "rag_top_k": c.rag.top_k, "rag_version": RAG_VERSION,
                "rag_backend": resolved_backend(c),
                "ablation": [c.ablation.confidence_check, c.ablation.escalation, c.ablation.risk_estimator,
                             c.ablation.graph_builder],
                "gates": {k: get_param(c, k) for k in TUNABLE},
                "tier_costs": c.budgets.tier_costs,          # escalation is priced from these logged averages
                "learned": self._learned_hash(),
                "sim": sim_fingerprint(c)}

    def _learned_hash(self) -> Optional[str]:
        r = getattr(self, "learned", None)
        if r is None:
            return None
        import hashlib
        import json as _json

        return hashlib.sha256(_json.dumps(r.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def run(self, query: str) -> dict:
        """Route one query through NeuroRoute (frozen thresholds); returns the flat benchmark record."""
        r = self.nr.run(query, log=False)
        sc_cost = sum(t["cost_usd"] for t in r.trace if t["node_id"] == "self_consistency")
        err = next((t["error"] for t in r.trace if t.get("error")), None)
        return {"answer": r.answer, "cost_usd": r.total_cost_usd, "latency_ms": r.total_latency_ms, "path": r.path,
                "models_used": r.models_used, "escalated": r.escalated, "planned_jump": bool(r.planned_jump),
                "n_escalations": sum(e["escalate"] for e in r.escalations),
                "first_tier": r.steps[0]["tier"], "final_tier": r.final_tier, "cheap_path": r.final_tier == "small",
                "router_cost_usd": float(r.estimate.get("cost_usd", 0.0)),
                "router_latency_ms": float(r.estimate.get("latency_ms", 0.0)), "selfcons_cost_usd": sc_cost,
                "status": r.status, "error": err, "confidence": r.confidence, "risk_tier": r.risk_tier,
                "stop_reason": r.stop_reason, "needs_review": r.review is not None,
                "review_reason": r.review["reason"] if r.review else ""}


class LearnedRouterSystem:
    """The learned router, one shot: the estimator runs, the model picks a rung, that rung's answer is final."""

    def __init__(self, cfg: Config, components: dict, router: "LearnedRouter"):
        from pipeline import NeuroRoute

        self.name, self.router = "learned_router", router
        self.cfg = copy.deepcopy(cfg)
        self.cfg.optimizer = replace(self.cfg.optimizer, enabled=False, load_learned=False)
        self.cfg.semantic_cache = replace(self.cfg.semantic_cache, enabled=False)
        self.nr = NeuroRoute(self.cfg, components)

    def fingerprint(self) -> dict:
        """Models, the learned router's weights and λ, the simulator."""
        import hashlib
        import json as _json

        c = self.cfg
        return {"system": self.name, "mode": c.mode,
                "models": {r: [c.spec(r).provider, c.spec(r).model] for r in
                           ("small", "medium", "large", "verifier", "estimator", "extractor")},
                "router": hashlib.sha256(_json.dumps(self.router.to_dict(), sort_keys=True).encode()).hexdigest()[:16],
                "rag_top_k": c.rag.top_k, "rag_version": RAG_VERSION, "rag_backend": resolved_backend(c),
                "sim": sim_fingerprint(c)}

    def run(self, query: str) -> dict:
        """Estimate, pick a rung, run it once; returns the flat benchmark record."""
        from eval.tier_outcomes import features, rule_rung
        from router.budget import assign_budget

        est = self.nr.estimator.estimate(query, False)
        rung = self.router.choose(features(est, query, rule_rung(self.nr, query, est)))
        g = self.nr.builder.build_tier(query, est, rung, False)
        g.budget = assign_budget(est.difficulty, est.risk, est.risk_tier, g.expected_cost_usd, g.expected_latency_ms,
                                 self.cfg).to_dict()
        r = self.nr.executor.run(g, log=False)                 # charges the estimator, like NeuroRoute's first step
        err = next((t.error for t in r.trace if t.error), None)
        return {"answer": r.answer, "cost_usd": r.total_cost_usd, "latency_ms": r.total_latency_ms, "path": r.path,
                "models_used": r.models_used, "escalated": False, "n_escalations": 0, "first_tier": rung,
                "final_tier": rung, "cheap_path": rung == "small", "router_cost_usd": float(est.cost_usd),
                "router_latency_ms": float(est.latency_ms), "selfcons_cost_usd": 0.0, "status": r.status,
                "error": err, "confidence": r.confidence, "risk_tier": est.risk_tier}


def build_systems(cfg: Config, components: dict, names: Optional[list] = None) -> dict:
    """Instantiate the named systems (fixed pipelines, NeuroRoute and ablations) sharing ``components``."""
    k = cfg.rag.top_k
    fixed = {
        "always_small": lambda: [GraphNode("answer", "small_llm", "answer")],
        "always_large": lambda: [GraphNode("answer", "large_llm", "answer")],
        "fixed_rag_medium": lambda: [GraphNode("rag", "rag", "context", params={"top_k": k, "multi_hop": False}),
                                     GraphNode("answer", "medium_llm", "answer", depends_on=["rag"])],
        "fixed_rag_large": lambda: [GraphNode("rag", "rag", "context", params={"top_k": k, "multi_hop": False}),
                                    GraphNode("answer", "large_llm", "answer", depends_on=["rag"])],
        "kitchen_sink": lambda: [GraphNode("rag", "rag", "context", params={"top_k": k, "multi_hop": True}),
                                 GraphNode("calculator", "calculator", "tool"),
                                 GraphNode("answer", "large_llm", "answer", depends_on=["rag", "calculator"]),
                                 GraphNode("verify", "verifier", "verify", depends_on=["answer", "rag"])],
    }
    out = {}
    for name in names or SYSTEMS:
        if name == "neuroroute" or name in ABLATIONS:
            out[name] = NeuroRouteSystem(cfg, components, name, ABLATIONS.get(name))
        elif name in LEARNED:
            from router.learned import LearnedRouter

            router = LearnedRouter.load()
            if router is None:
                raise SystemExit(f"{name}: no trained learned router (data/learned_router.json). "
                                 "Run: python scripts/train_learned_router.py")
            if router.mode != cfg.mode:
                raise SystemExit(f"{name}: data/learned_router.json was trained in {router.mode} mode, this run is "
                                 f"{cfg.mode}. Retrain: python scripts/train_learned_router.py")
            if name == "learned_router":
                out[name] = LearnedRouterSystem(cfg, components, router)
            else:
                sys_ = NeuroRouteSystem(cfg, components, name)
                sys_.nr.tier_chooser = router.chooser(sys_.nr)
                sys_.learned = router
                out[name] = sys_
        else:
            out[name] = FixedSystem(name, cfg, components, fixed[name])
    return out
