"""Graph builder: different inputs produce different node sets (not just different models)."""
from __future__ import annotations

from dataclasses import replace

from config import load_config
from router.estimator import ComplexityEstimator, Estimate
from router.graph_builder import ExecutionGraph, GraphBuilder


def est(difficulty: float = 0.2, risk: float = 0.1, cat: str = "none", ret: bool = False, tool: bool = False,
        vision: bool = False) -> Estimate:
    """A hand-made estimate, so each graph shape is tested independently of the estimator."""
    return Estimate(difficulty, ret, tool, vision, risk, cat, "test", p_retrieval=float(ret), p_tool=float(tool),
                    p_vision=float(vision))


def node_set(g: ExecutionGraph) -> frozenset:
    """Components with their roles and parameters: the graph's shape, independent of node order."""
    return frozenset((n.component, n.role, tuple(sorted(n.params.items()))) for n in g.nodes)


def test_each_kind_of_query_gets_its_own_node_set() -> None:
    cfg = load_config("mock")
    cfg.graph = replace(cfg.graph, vision_available=True)
    b = GraphBuilder(cfg)
    graphs = {
        "easy": b.build("What is the capital of Kenya?", est()),
        "math": b.build("What is 784 times 63?", est(tool=True)),
        "docs": b.build("What is the refund window for Helix Atlas Pro?", est(ret=True)),
        "multi_hop_docs": b.build("Who leads the team that owns Helix Orbit Max?", est(difficulty=0.5, ret=True)),
        "hard": b.build("Explain why P vs NP matters.", est(difficulty=0.8)),
        "high_risk": b.build("Max daily dose of Zorvatin?", est(risk=0.9, cat="medical", ret=True)),
        "image": b.build("What is the total on this receipt?", est(vision=True), has_image=True),
    }
    sets = {k: node_set(g) for k, g in graphs.items()}
    assert len(set(sets.values())) == len(sets), "two different kinds of query got the same node set"
    comps = {k: set(g.components) for k, g in graphs.items()}
    assert comps["easy"] == {"small_llm"}
    assert "calculator" in comps["math"] and "rag" in comps["docs"] and "vision" in comps["image"]
    assert "large_llm" in comps["hard"] and {"rag", "large_llm", "verifier"} <= comps["high_risk"]
    rag_mh = next(n for n in graphs["multi_hop_docs"].nodes if n.component == "rag")
    assert rag_mh.params["multi_hop"] is True
    for g in graphs.values():
        g.validate()                                     # every graph is a valid DAG with known components


def test_real_estimates_give_different_graphs() -> None:
    cfg = load_config("mock")
    e, b = ComplexityEstimator(cfg), GraphBuilder(cfg)
    queries = ["What is the capital of Kenya?", "What is 784 times 63 minus 2440 divided by 8 plus 91?",
               "What is the refund window for Helix Atlas Pro?",
               "What is the maximum daily dose of Zorvatin for adults?"]
    sigs = [b.build(q, e.estimate(q)).signature for q in queries]
    assert len(set(sigs)) == len(sigs), sigs
