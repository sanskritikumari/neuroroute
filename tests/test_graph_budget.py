"""Graph builder + budget tests."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from config import load_config
from router.budget import Budget, assign_budget
from router.estimator import ComplexityEstimator, Estimate
from router.graph_builder import ExecutionGraph, GraphBuilder, GraphNode

CASES = json.loads((Path(__file__).parent / "estimator_cases.json").read_text())

# expected graph shape for each of the 15 estimator test queries
EXPECTED = {
    "trivia": "small_llm",
    "simple_math": "small_llm",
    "big_arithmetic": "calculator → small_llm",
    "word_problem": "calculator → small_llm",
    "kb_lookup": "rag → small_llm",
    "kb_multihop": "rag(2-hop) → large_llm",
    "dose_lookup": "rag → large_llm → verifier",
    "drug_interaction_public": "large_llm ‖ small_llm → verifier",
    "legal_msa": "rag → large_llm → verifier",
    "financial_advice": "large_llm → verifier",
    "logic_puzzle": "large_llm",
    "vision_relevant": "small_llm",          # vision switched off in this fixture (see test_vision_node_when_available)
    "vision_irrelevant": "small_llm",
    "hard_explanation": "large_llm",
    "medical_emergency": "large_llm ‖ small_llm → verifier",
}


@pytest.fixture(scope="module")
def cfg():
    c = load_config("mock")
    c.graph = replace(c.graph, vision_available=False)    # explicit: vision depends on tesseract being installed
    return c


@pytest.fixture(scope="module")
def graphs(cfg):
    est, gb = ComplexityEstimator(cfg), GraphBuilder(cfg)
    return {c["id"]: gb.build(c["query"], est.estimate(c["query"], c["has_image"]), c["has_image"]) for c in CASES}


def mk(difficulty=0.2, risk=0.1, cat="none", ret=False, tool=False, vision=False) -> Estimate:
    return Estimate(difficulty, ret, tool, vision, risk, cat, "test", p_retrieval=float(ret), p_tool=float(tool),
                    p_vision=float(vision))


# ------------------------------------------------------------------ graphs
@pytest.mark.parametrize("cid", list(EXPECTED))
def test_expected_graph_shape(graphs, cid):
    assert graphs[cid].signature == EXPECTED[cid]


def test_different_queries_get_different_node_combinations(graphs):
    combos = {tuple(sorted(g.components)) for g in graphs.values()}
    assert len(combos) >= 7
    patterns = {g.pattern for g in graphs.values()}
    assert {"small", "calculator+small", "rag+small", "rag+large", "large", "rag+large+verify",
            "large+second_opinion+verify"} <= patterns


def test_nodes_only_when_needed(graphs, cfg):
    for g in graphs.values():
        e = g.estimate
        assert ("rag" in g.components) == e["needs_retrieval"]
        assert ("calculator" in g.components) == e["needs_tool"]
        assert ("verifier" in g.components) == (e["risk"] >= cfg.graph.verify_risk)


def test_graph_is_valid_dag_and_json_serialisable(graphs):
    for g in graphs.values():
        d = json.loads(g.to_json())
        assert d == json.loads(json.dumps(g.to_dict()))
        pos = {i: k for k, st in enumerate(d["stages"]) for i in st}
        assert all(pos[a] < pos[b] for a, b in d["edges"])            # dependencies run first
        assert sorted(pos) == sorted(n["id"] for n in d["nodes"])
        assert d["expected"]["cost_usd"] > 0 and d["budget"]["max_cost_usd"] >= d["expected"]["cost_usd"]
        assert "digraph" in g.to_dot()


def test_verifier_sees_answers_and_evidence(graphs):
    g = graphs["dose_lookup"].node_map
    assert set(g["verify"].depends_on) == {"answer", "rag"} and g["answer"].depends_on == ["rag"]
    h = graphs["medical_emergency"].node_map
    assert h["answer"].component != h["second_opinion"].component        # different model family
    assert set(h["verify"].depends_on) == {"answer", "second_opinion"}


def test_escalation_options_exclude_what_is_planned(graphs):
    assert graphs["trivia"].escalation_options[:2] == ["upgrade_to_large", "add_verifier"]
    assert "rag_multi_hop" in graphs["kb_lookup"].escalation_options
    dose = graphs["dose_lookup"].escalation_options
    assert "add_verifier" not in dose and "upgrade_to_large" not in dose and "add_second_opinion" in dose


def test_vision_node_when_available(cfg):
    c = load_config("mock")
    c.graph = replace(c.graph, vision_available=True)
    g = GraphBuilder(c).build("How many dogs are in this photo?", mk(vision=True), has_image=True)
    assert g.signature == "vision → small_llm"
    g2 = GraphBuilder(cfg).build("How many dogs are in this photo?", mk(vision=True), has_image=True)
    assert "vision" not in g2.components and g2.notes


def test_thresholds_are_tunable():
    c = load_config("mock")
    c.graph = replace(c.graph, verify_risk=0.95, second_model_risk=0.99)
    g = GraphBuilder(c).build("dose?", mk(risk=0.8, cat="medical", ret=True))
    assert "verifier" not in g.components


def test_validation_rejects_bad_graphs():
    bad = [[GraphNode("a", "small_llm", "answer", ["b"]), GraphNode("b", "rag", "context", ["a"])],   # cycle
           [GraphNode("a", "small_llm", "answer", ["zzz"])],                                         # unknown dep
           [GraphNode("a", "rag", "context")],                                                       # no answer
           [GraphNode("a", "gpt9", "answer")]]                                                        # unknown component
    for nodes in bad:
        with pytest.raises(ValueError):
            ExecutionGraph("q", "x", nodes, "low", 0.7, {}, {}, []).validate()


# ------------------------------------------------------------------ budget
def test_budget_grows_with_risk_and_difficulty(cfg):
    lo = assign_budget(0.2, 0.1, "low", cfg=cfg)
    hi_risk = assign_budget(0.2, 0.8, "high", cfg=cfg)
    hard = assign_budget(0.8, 0.1, "low", cfg=cfg)
    assert hi_risk.max_cost_usd > lo.max_cost_usd and hi_risk.max_escalation_steps > lo.max_escalation_steps
    assert hard.max_cost_usd > lo.max_cost_usd and hard.max_latency_ms > lo.max_latency_ms
    assert hard.max_escalation_steps == lo.max_escalation_steps + 1           # extra step for hard queries


def test_budget_covers_plan_and_respects_absolute_caps(cfg):
    b = assign_budget(0.1, 0.1, "low", planned_cost_usd=0.01, planned_latency_ms=9000, cfg=cfg)
    assert b.max_cost_usd >= 0.01 * cfg.budgets.plan_headroom and any("planned graph" in r for r in b.rationale)
    capped = assign_budget(1.0, 1.0, "high", planned_cost_usd=1.0, planned_latency_ms=1e6, cfg=cfg)
    assert capped.max_cost_usd == cfg.budgets.absolute_max_cost_usd
    assert capped.max_latency_ms == cfg.budgets.absolute_max_latency_ms
    assert capped.max_escalation_steps <= cfg.budgets.absolute_max_escalation_steps


def test_hard_stop_rule():
    b = Budget(max_cost_usd=0.001, max_latency_ms=1000, max_escalation_steps=1)
    assert b.check(500, 0.0005)                                  # allowed
    assert b.check(500, 0.002).stop and "cost" in b.check(500, 0.002).reason
    assert b.check(1500, 0.0).stop and "latency" in b.check(1500, 0.0).reason
    b.charge({"latency_ms": 400, "cost_usd": 0.0004, "metadata": {}}, escalation=True)
    assert b.check(10, 0.0, escalation=True).stop                # escalation steps used up
    assert b.check(10, 0.0, escalation=False)                    # planned steps may still run
    b.charge({"latency_ms": 900, "cost_usd": 0.0, "metadata": {}})   # ran slower than expected
    assert b.stopped == "latency limit reached" and b.check(0, 0).stop


def test_absolute_ceiling_applies_even_with_loose_limits():
    b = Budget(max_cost_usd=10.0, max_latency_ms=1e9, max_escalation_steps=99,
               absolute_max_cost_usd=0.05, absolute_max_latency_ms=30000)
    assert b.check(0, 0.06).stop and b.check(31000, 0).stop


def test_deadline_shrinks():
    b = Budget(0.01, 5000, 1)
    assert 0 < b.time_left_ms() <= 5000
    b.charge({"latency_ms": 4000, "cost_usd": 0.0, "metadata": {}})
    assert b.time_left_ms() <= 1000
