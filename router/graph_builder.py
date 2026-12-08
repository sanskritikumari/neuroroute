"""Execution-graph builder: estimate → DAG of component nodes with dependencies.

    graph = GraphBuilder().build(query, estimate)
    graph.to_json()        # serialisable for the dashboard / logs
    graph.stages           # [[node ids that can run in parallel], ...] in dependency order

The graph's *shape* depends on what the query needs, not just which model runs:

    easy                          small_llm
    exact maths                   calculator → small_llm
    private-doc lookup            rag → small_llm
    harder / multi-hop lookup     rag(2-hop) → large_llm
    hard reasoning                large_llm
    high risk                     [rag →] large_llm → verifier
    very high risk                [rag →] large_llm ‖ small_llm (second opinion) → verifier

Rules (thresholds in ``config.GraphConfig`` and ``config.Thresholds``):
  * rag          if needs_retrieval; 2-hop when difficulty >= multihop_difficulty
  * calculator   if needs_tool (extraction by rules, or by the LLM step for word problems)
  * answer       large_llm if difficulty >= large_model_difficulty, or risk >= large_for_risk,
                 or retrieval with difficulty >= rag_large_difficulty; otherwise small_llm
  * verifier     if risk >= verify_risk; it depends on the answer(s) and sees the retrieved context
  * second model if risk >= second_model_risk: an independent answer from the other model, in parallel
  * vision       only if a vision component is configured; otherwise the graph notes it

Each graph also carries the acceptance threshold for its risk tier, its expected
cost and critical-path latency, the per-query budget (router/budget.py), and the
escalation options still available (things not already in the graph).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from components.calculator import rule_extract
from config import CONFIG, Config

from .budget import COMPONENT_ROLE, assign_budget, estimate_cost
from .estimator import Estimate, risk_tier

COMPONENTS = {"small_llm", "medium_llm", "large_llm", "rag", "calculator", "verifier", "vision"}
LADDER_MODEL = {"small": "small_llm", "rag_medium": "medium_llm", "large": "large_llm", "multi_verify": "large_llm"}


@dataclass
class GraphNode:
    id: str
    component: str
    role: str                       # context | tool | answer | second_opinion | verify
    depends_on: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    reason: str = ""
    expected_ms: float = 0.0
    expected_usd: float = 0.0


@dataclass
class ExecutionGraph:
    query: str
    pattern: str
    nodes: list                      # GraphNode
    risk_tier: str
    accept_threshold: float
    budget: dict
    estimate: dict
    escalation_options: list
    notes: list = field(default_factory=list)

    # ---------------------------------------------------------- structure
    @property
    def node_map(self) -> dict[str, GraphNode]:
        """Nodes by id."""
        return {n.id: n for n in self.nodes}

    @property
    def edges(self) -> list[list[str]]:
        """Dependency edges as [from, to] pairs."""
        return [[d, n.id] for n in self.nodes for d in n.depends_on]

    @property
    def stages(self) -> list[list[str]]:
        """Topological levels: nodes in one stage have no dependency on each other."""
        done: set[str] = set()
        remaining = {n.id: set(n.depends_on) for n in self.nodes}
        out = []
        while remaining:
            ready = [i for i, deps in remaining.items() if deps <= done]
            if not ready:
                raise ValueError(f"cycle in graph: {sorted(remaining)}")
            out.append(ready)
            done.update(ready)
            for i in ready:
                del remaining[i]
        return out

    @property
    def components(self) -> list[str]:
        """Component of each node, in order."""
        return [n.component for n in self.nodes]

    @property
    def signature(self) -> str:
        """Compact shape, e.g. 'rag → large_llm ‖ small_llm → verifier'."""
        nm = self.node_map
        return " → ".join(" ‖ ".join(nm[i].component + ("(2-hop)" if nm[i].params.get("multi_hop") else "")
                                     for i in st) for st in self.stages)

    @property
    def expected_cost_usd(self) -> float:
        """Planned cost: the sum over nodes."""
        return sum(n.expected_usd for n in self.nodes)

    @property
    def expected_latency_ms(self) -> float:
        """Planned latency: the slowest node of each stage, summed over stages."""
        nm = self.node_map
        return sum(max(nm[i].expected_ms for i in st) for st in self.stages)   # critical path by stage

    def validate(self) -> None:
        """Raise ValueError on duplicate ids, unknown components, missing dependencies or cycles."""
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node ids")
        for n in self.nodes:
            if n.component not in COMPONENTS:
                raise ValueError(f"unknown component {n.component}")
            missing = set(n.depends_on) - set(ids)
            if missing:
                raise ValueError(f"{n.id} depends on unknown nodes {missing}")
        self.stages  # noqa: B018 - raises on cycles
        if not any(n.role == "answer" for n in self.nodes):
            raise ValueError("graph has no answering node")

    # -------------------------------------------------------------- output
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view for logs and the dashboard."""
        return {
            "version": 1,
            "query": self.query,
            "pattern": self.pattern,
            "signature": self.signature,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": self.edges,
            "stages": self.stages,
            "risk_tier": self.risk_tier,
            "accept_threshold": self.accept_threshold,
            "expected": {"cost_usd": round(self.expected_cost_usd, 7), "latency_ms": round(self.expected_latency_ms, 1)},
            "budget": self.budget,
            "escalation_options": self.escalation_options,
            "estimate": self.estimate,
            "notes": self.notes,
        }

    def to_json(self, **kw: Any) -> str:
        """The graph as JSON text."""
        return json.dumps(self.to_dict(), **kw)

    def to_dot(self) -> str:
        """Graphviz DOT for the dashboard (st.graphviz_chart)."""
        from ui.theme import COLOR, COMPONENT          # every colour comes from ui/theme.py

        lines = ["digraph G {", f'rankdir=LR; bgcolor="{COLOR["bg"]}"; nodesep=0.3; ranksep=0.5;',
                 'node [fontname="Helvetica" fontsize=11 shape=box style="filled,rounded" penwidth=1.2];',
                 f'edge [color="{COLOR["text_muted"]}" arrowsize=0.7];',
                 f'q [label="query" shape=circle fillcolor="{COLOR["accent"]}" color="{COLOR["accent"]}" '
                 f'fontcolor="{COLOR["on_accent"]}" width=0.55];']
        for n in self.nodes:
            fill = COLOR["surface"]
            font = COLOR["text_strong"]
            extra = "\\n2-hop" if n.params.get("multi_hop") else ""
            extra += "\\n(second opinion)" if n.role == "second_opinion" else ""
            lines.append(f'{n.id} [label="{n.component}{extra}\\n~{n.expected_ms:.0f} ms" fillcolor="{fill}" '
                         f'fontcolor="{font}" color="{COMPONENT.get(n.component, COLOR["border_strong"])}" penwidth=2.5];')
            if not n.depends_on:
                lines.append(f"q -> {n.id};")
        lines += [f"{a} -> {b};" for a, b in self.edges]
        lines.append("}")
        return "\n".join(lines)


class GraphBuilder:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or CONFIG

    def _llm_cost(self, role: str, n_chunks: int = 0, extra_in: int = 0) -> tuple[float, float]:
        b = self.cfg.budgets
        return estimate_cost(role, b.base_prompt_tokens + n_chunks * b.tokens_per_chunk + extra_in, cfg=self.cfg)

    def build(self, query: str, est: Estimate, has_image: bool = False) -> ExecutionGraph:
        """Compose the first graph for a query from its estimate: context / tool nodes, answer model, verifier, budget."""
        g, th = self.cfg.graph, self.cfg.thresholds
        tier = risk_tier(est.risk, self.cfg)
        nodes: list[GraphNode] = []
        notes: list[str] = []
        context_ids: list[str] = []
        n_chunks = 0

        # ---- context / tool nodes (no dependencies: they run in parallel)
        if est.needs_vision:
            if g.vision_available:
                vms, vusd = estimate_cost("vision", cfg=self.cfg)
                nodes.append(GraphNode("vision", "vision", "context", reason="question is about the attached image (OCR)",
                                       expected_ms=vms, expected_usd=vusd))
                context_ids.append("vision")
            else:
                notes.append("needs vision, but no vision component is configured (VISION_AVAILABLE=false): "
                             "the answer will rely on the text only")
        if est.needs_retrieval:
            multi = est.difficulty >= g.multihop_difficulty
            k = self.cfg.rag.top_k
            ms, usd = estimate_cost("rag", cfg=self.cfg)
            nodes.append(GraphNode("rag", "rag", "context", params={"top_k": k, "multi_hop": multi},
                                   reason=f"needs private knowledge (p={est.p_retrieval:.2f})"
                                          + ("; 2-hop for a harder lookup" if multi else ""),
                                   expected_ms=ms * (2 if multi else 1), expected_usd=usd))
            context_ids.append("rag")
            n_chunks = k + (2 if multi else 0)
        if est.needs_tool:
            by_rules = rule_extract(query) is not None
            ms, usd = estimate_cost("calculator", cfg=self.cfg)
            if not by_rules:
                ems, eusd = estimate_cost("extractor", cfg=self.cfg)
                ms, usd = ms + ems, usd + eusd
            nodes.append(GraphNode("calculator", "calculator", "tool",
                                   params={"extraction": "rules" if by_rules else "llm"},
                                   reason=f"exact arithmetic (p={est.p_tool:.2f}), "
                                          + ("explicit expression" if by_rules else "word problem: LLM extracts the expression"),
                                   expected_ms=ms, expected_usd=usd))
            context_ids.append("calculator")

        # ---- answering model
        why = []
        if est.difficulty >= th.large_model_difficulty:
            why.append(f"difficulty {est.difficulty:.2f} >= {th.large_model_difficulty}")
        if est.risk >= g.large_for_risk:
            why.append(f"risk {est.risk:.2f} >= {g.large_for_risk}")
        if est.needs_retrieval and est.difficulty >= g.rag_large_difficulty:
            why.append(f"retrieval + difficulty {est.difficulty:.2f} >= {g.rag_large_difficulty}")
        answer = "large_llm" if why else "small_llm"
        ms, usd = self._llm_cost(COMPONENT_ROLE[answer], n_chunks, 20 if est.needs_tool else 0)
        nodes.append(GraphNode("answer", answer, "answer", depends_on=list(context_ids),
                               reason="; ".join(why) if why else "easy and low risk: cheapest model",
                               expected_ms=ms, expected_usd=usd))
        answer_ids = ["answer"]

        # ---- independent second opinion for very high risk
        if est.risk >= g.second_model_risk:
            other = "small_llm" if answer == "large_llm" else "large_llm"
            ms, usd = self._llm_cost(COMPONENT_ROLE[other], n_chunks)
            nodes.append(GraphNode("second_opinion", other, "second_opinion", depends_on=list(context_ids),
                                   reason=f"risk {est.risk:.2f} >= {g.second_model_risk}: independent answer from a "
                                          "different model family", expected_ms=ms, expected_usd=usd))
            answer_ids.append("second_opinion")

        # ---- verifier
        if est.risk >= g.verify_risk:
            ms, usd = self._llm_cost("verifier", n_chunks, 60 * len(answer_ids))
            nodes.append(GraphNode("verify", "verifier", "verify",
                                   depends_on=answer_ids + [c for c in context_ids if c in ("rag", "vision")],
                                   reason=f"risk {est.risk:.2f} >= {g.verify_risk} ({est.risk_category})",
                                   expected_ms=ms, expected_usd=usd))

        pattern = self._pattern(nodes)
        escalation = self._escalation_options(est, nodes)
        graph = ExecutionGraph(query, pattern, nodes, tier, th.accept[tier], {}, {}, escalation, notes)
        graph.validate()
        budget = assign_budget(est.difficulty, est.risk, tier, graph.expected_cost_usd, graph.expected_latency_ms, self.cfg)
        graph.budget = budget.to_dict()
        graph.estimate = {k: v for k, v in est.to_dict().items() if k not in ("heuristic", "llm")}
        return graph

    # ------------------------------------------------------------ ladder
    def tier_of(self, graph: ExecutionGraph) -> str:
        """Which escalation-ladder rung a graph sits on."""
        nodes = graph.nodes
        answer = next(n for n in nodes if n.role == "answer").component
        if any(n.role == "second_opinion" for n in nodes) and any(n.role == "verify" for n in nodes):
            return "multi_verify"
        return {"large_llm": "large", "medium_llm": "rag_medium"}.get(answer, "small")

    def build_tier(self, query: str, est: Estimate, tier: str, has_image: bool = False,
                   keep_rag_params: Optional[dict] = None) -> ExecutionGraph:
        """Graph for one rung of the escalation ladder:

            small         [context →] small_llm
            rag_medium    [rag →] [calculator →] medium_llm
            large         [rag(2-hop) →] [calculator →] large_llm [→ verifier if high risk]
            multi_verify  [rag(2-hop) →] [calculator →] large_llm ‖ medium_llm → verifier

        Context nodes keep the same ids as in earlier graphs, so the executor can reuse their results.
        RAG joins on escalation when retrieval is at all plausible (p >= escalation.rag_min_p).
        ``keep_rag_params`` (escalations made only for the high-risk rule) keeps the earlier retrieval
        settings, so its chunks, and the answers built on them, are reused instead of re-fetched.
        """
        g, esc = self.cfg.graph, self.cfg.escalation
        level = esc.ladder.index(tier)
        nodes: list[GraphNode] = []
        ctx: list[str] = []
        n_chunks = 0
        if est.needs_vision and g.vision_available:          # same id as the first graph: OCR is reused, not re-run
            vms, vusd = estimate_cost("vision", cfg=self.cfg)
            nodes.append(GraphNode("vision", "vision", "context", reason=f"{tier}: text from the attached image (OCR)",
                                   expected_ms=vms, expected_usd=vusd))
            ctx.append("vision")
            n_chunks += 1
        if est.needs_retrieval or (level >= 1 and est.p_retrieval >= esc.rag_min_p):
            multi = level >= 2 or est.difficulty >= g.multihop_difficulty
            params = {"top_k": self.cfg.rag.top_k, "multi_hop": multi}
            if keep_rag_params:
                params = dict(keep_rag_params)
                multi = bool(params.get("multi_hop"))
            ms, usd = estimate_cost("rag", cfg=self.cfg)
            nodes.append(GraphNode("rag", "rag", "context", params=params,
                                   reason=f"{tier}: retrieval (p={est.p_retrieval:.2f})" + ("; 2-hop" if multi else ""),
                                   expected_ms=ms * (2 if multi else 1), expected_usd=usd))
            ctx.append("rag")
            n_chunks += self.cfg.rag.top_k + (2 if multi else 0)
        if est.needs_tool or (level >= 1 and est.p_tool >= esc.rag_min_p):
            by_rules = rule_extract(query) is not None
            ms, usd = estimate_cost("calculator", cfg=self.cfg)
            if not by_rules:
                ems, eusd = estimate_cost("extractor", cfg=self.cfg)
                ms, usd = ms + ems, usd + eusd
            nodes.append(GraphNode("calculator", "calculator", "tool", params={"extraction": "rules" if by_rules else "llm"},
                                   reason=f"{tier}: exact arithmetic (p={est.p_tool:.2f})", expected_ms=ms, expected_usd=usd))
            ctx.append("calculator")
        model = LADDER_MODEL[tier]
        ms, usd = self._llm_cost(COMPONENT_ROLE[model], n_chunks)
        nodes.append(GraphNode("answer", model, "answer", depends_on=list(ctx), reason=f"escalation tier '{tier}'",
                               expected_ms=ms, expected_usd=usd))
        answers = ["answer"]
        if tier == "multi_verify":
            ms, usd = self._llm_cost("medium", n_chunks)
            nodes.append(GraphNode("second_opinion", "medium_llm", "second_opinion", depends_on=list(ctx),
                                   reason="multi-model: independent second answer", expected_ms=ms, expected_usd=usd))
            answers.append("second_opinion")
        if tier == "multi_verify" or est.risk >= g.verify_risk:
            ms, usd = self._llm_cost("verifier", n_chunks, 60 * len(answers))
            nodes.append(GraphNode("verify", "verifier", "verify", depends_on=answers + [c for c in ctx if c in ("rag", "vision")],
                                   reason=f"{tier}: verification" + (f" (risk {est.risk:.2f})" if est.risk >= g.verify_risk else ""),
                                   expected_ms=ms, expected_usd=usd))
        tier_risk = risk_tier(est.risk, self.cfg)
        graph = ExecutionGraph(query, self._pattern(nodes), nodes, tier_risk, self.cfg.thresholds.accept[tier_risk], {},
                               {k: v for k, v in est.to_dict().items() if k not in ("heuristic", "llm")},
                               [], [f"escalation tier: {tier}"])
        graph.validate()
        return graph

    @staticmethod
    def _pattern(nodes: list[GraphNode]) -> str:
        comps = {n.component for n in nodes}
        roles = {n.role for n in nodes}
        parts = [c for c in ("vision", "rag", "calculator") if c in comps]
        ans = next((n.component for n in nodes if n.role == "answer"), "small_llm")
        parts.append({"large_llm": "large", "medium_llm": "medium"}.get(ans, "small"))
        if "second_opinion" in roles:
            parts.append("second_opinion")
        if "verify" in roles:
            parts.append("verify")
        return "+".join(parts)

    def _escalation_options(self, est: Estimate, nodes: list[GraphNode]) -> list[str]:
        """What the executor may still add if confidence is low, cheapest first."""
        comps = {n.component for n in nodes}
        rag = next((n for n in nodes if n.component == "rag"), None)
        answer = next(n for n in nodes if n.role == "answer").component
        esc_p = self.cfg.thresholds.escalate_component
        opts = []
        if rag is None and est.p_retrieval >= esc_p:
            opts.append("add_rag")
        if rag is not None and not rag.params.get("multi_hop"):
            opts.append("rag_multi_hop")
        if "calculator" not in comps and est.p_tool >= esc_p:
            opts.append("add_calculator")
        if answer == "small_llm":
            opts.append("upgrade_to_large")
        if "verifier" not in comps:
            opts.append("add_verifier")
        if not any(n.role == "second_opinion" for n in nodes):
            opts.append("add_second_opinion")
        return opts
