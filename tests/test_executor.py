"""Executor tests with scripted fake components (deterministic cost / latency / outputs),
plus an integration run over the real components in mock mode."""
from __future__ import annotations

import json

import pytest

from components.base import make_result
from config import load_config
from executor import Executor
from logger import REQUIRED, RunLogger
from router.estimator import ComplexityEstimator, Estimate
from router.graph_builder import GraphBuilder


class Fake:
    """Scripted component: records the context it received."""

    def __init__(self, name, answer="", ms=100.0, usd=0.001, error=None, **meta):
        self.name, self.answer, self.ms, self.usd, self.error, self.meta = name, answer, ms, usd, error, meta
        self.calls: list[dict] = []

    def run(self, query, context=None):
        self.calls.append(dict(context or {}))
        extra = dict(self.meta)
        if self.error:
            extra["error"] = self.error
        if self.name == "verifier":
            extra.setdefault("verified_answer", (context or {}).get("answer", ""))
        return make_result(self.name, "" if self.error else self.answer, self.ms, 100, 20,
                           0.0 if self.error else self.usd, **extra)


def fakes(**over):
    comps = {
        "rag": Fake("rag", "", 50, 0.0, chunks=[{"id": "1", "text": "Zorvatin max dose is 150 mg.", "source": "z.md",
                                                  "similarity": 0.8}]),
        "calculator": Fake("calculator", "49178", 5, 0.0, expression="784*63-2440/8+91"),
        "small_llm": Fake("small_llm", "150 mg", 300, 0.0001, model="small-m", self_confidence=0.8),
        "large_llm": Fake("large_llm", "150 mg", 2000, 0.004, model="large-m", self_confidence=0.9),
        "verifier": Fake("verifier", "correct", 800, 0.0005, model="ver-m", verdict="correct", score=0.92),
    }
    comps.update(over)
    return comps


def est(difficulty=0.2, risk=0.1, cat="none", ret=False, tool=False) -> Estimate:
    return Estimate(difficulty, ret, tool, False, risk, cat, "test", p_retrieval=float(ret), p_tool=float(tool),
                    latency_ms=10.0, cost_usd=0.00001)


@pytest.fixture
def cfg(tmp_path):
    c = load_config("mock")
    c.log_path = tmp_path / "runs.jsonl"
    return c


def graph(cfg, q="What is the maximum daily dose of Zorvatin?", **kw):
    return GraphBuilder(cfg).build(q, est(**kw))


HIGH = dict(difficulty=0.2, risk=0.8, cat="medical", ret=True)           # rag → large → verifier
VHIGH = dict(difficulty=0.2, risk=0.9, cat="medical", ret=False)         # large ‖ small → verifier


# ------------------------------------------------------------- happy path
def test_outputs_flow_forward_and_trace_is_complete(cfg):
    c = fakes()
    r = Executor(cfg, c).run(graph(cfg, **HIGH), log=False)
    assert r.status == "completed" and not r.budget_exhausted and r.answer == "150 mg"
    assert [t.node_id for t in r.trace] == ["rag", "answer", "verify"]
    assert c["large_llm"].calls[0]["chunks"][0]["source"] == "z.md"          # rag -> answer
    v = c["verifier"].calls[0]
    assert v["answer"] == "150 mg" and "chunks" in v                          # answer + evidence -> verifier
    sig = r.confidence_detail["signals"]
    assert sig["verifier"]["value"] == pytest.approx(0.92) and sig["grounding"]["available"]
    assert r.confidence > 0.85 and not r.confidence_detail["self_consistency_computed"]   # cheap signals sufficed
    for t in r.trace:
        assert t.status == "ok" and t.latency_ms > 0 and t.expected_ms > 0


def test_cumulative_cost_and_latency(cfg):
    r = Executor(cfg, fakes()).run(graph(cfg, **HIGH), log=False)
    costs = [t.cumulative_cost_usd for t in r.trace]
    assert costs == sorted(costs) and r.total_cost_usd == pytest.approx(0.00001 + 0 + 0.004 + 0.0005)
    assert r.total_latency_ms == pytest.approx(10 + 50 + 2000 + 800)          # estimator + sequential stages
    assert r.trace[-1].cumulative_latency_ms == pytest.approx(r.total_latency_ms)


def test_parallel_stage_counts_slowest_node_once(cfg):
    r = Executor(cfg, fakes()).run(graph(cfg, **VHIGH), log=False)
    s0 = [t for t in r.trace if t.stage == 0]
    assert {t.node_id for t in s0} == {"answer", "second_opinion"}
    assert r.total_latency_ms == pytest.approx(10 + 2000 + 800)              # max(2000, 300), not the sum
    assert r.total_cost_usd == pytest.approx(0.00001 + 0.004 + 0.0001 + 0.0005)


def test_calculator_result_reaches_the_model(cfg):
    c = fakes(small_llm=Fake("small_llm", "49178", 300, 0.0001, model="s"))
    r = Executor(cfg, c).run(graph(cfg, "What is 784 times 63 minus 2440 divided by 8 plus 91?", tool=True), log=False)
    assert c["small_llm"].calls[0]["calculation"] == {"expression": "784*63-2440/8+91", "value": "49178"}
    assert r.path == ["calculator", "small_llm"]


# ---------------------------------------------------------------- budget
def test_budget_exhausted_returns_best_answer_so_far(cfg):
    g = graph(cfg, **HIGH)
    exp = {n.id: n.expected_usd for n in g.nodes}
    # enough for the planned rag + answer (checks use planned estimates), not for the verifier
    g.budget["max_cost_usd"] = 0.00001 + exp["rag"] + exp["answer"] + 1e-7
    large = Fake("large_llm", "150 mg", 2000, exp["answer"], model="large-m", self_confidence=0.9)  # costs as planned
    r = Executor(cfg, fakes(large_llm=large)).run(g, log=False)
    assert r.budget_exhausted and r.status == "budget_exhausted" and "cost limit" in r.stop_reason
    assert r.answer == "150 mg"                                               # best answer so far
    st = {t.node_id: t.status for t in r.trace}
    assert st == {"rag": "ok", "answer": "ok", "verify": "skipped"}
    assert "budget" in next(t for t in r.trace if t.node_id == "verify").skip_reason
    assert r.total_cost_usd <= g.budget["max_cost_usd"]


def test_overrun_after_the_fact_stops_the_run(cfg):
    g = graph(cfg, **HIGH)
    g.budget["max_latency_ms"] = 1500          # plan expects ~60 + ~2200 ms ... the large model takes 2000
    slow_rag = Fake("rag", "", 1600, 0.0, chunks=[])
    r = Executor(cfg, fakes(rag=slow_rag)).run(g, log=False)
    assert r.budget_exhausted and r.answer == "" and r.status == "budget_exhausted"
    assert [t.status for t in r.trace] == ["ok", "skipped", "skipped"]


def test_parallel_stage_admits_by_priority(cfg):
    g = graph(cfg, **VHIGH)
    exp = {n.id: n for n in g.nodes}
    g.budget["max_cost_usd"] = 0.00001 + exp["answer"].expected_usd + 1e-7   # only the primary answer fits
    r = Executor(cfg, fakes()).run(g, log=False)
    st = {t.node_id: t.status for t in r.trace}
    assert st["answer"] == "ok" and st["second_opinion"] == "skipped" and st["verify"] == "skipped"
    assert r.budget_exhausted and r.answer == "150 mg"


def test_provider_timeout_is_clamped_to_time_left(cfg):
    c = fakes()
    g = graph(cfg, **HIGH)
    Executor(cfg, c, parallel=False).run(g, log=False)
    t = c["large_llm"].calls[0]["timeout_s"]
    assert 0 < t <= g.budget["max_latency_ms"] / 1000


# --------------------------------------------------------------- failures
def test_failed_rag_does_not_block_the_answer(cfg):
    c = fakes(rag=Fake("rag", error="chroma down"))
    r = Executor(cfg, c).run(graph(cfg, **HIGH), log=False)
    assert r.trace[0].status == "error" and r.trace[0].error == "chroma down"
    assert "chunks" not in c["large_llm"].calls[0] and r.answer == "150 mg"


def test_failed_primary_falls_back_to_second_opinion(cfg):
    c = fakes(large_llm=Fake("large_llm", error="HTTP 503"))
    r = Executor(cfg, c).run(graph(cfg, **VHIGH), log=False)
    assert c["verifier"].calls[0]["answer"] == "150 mg"                        # verifier checks the survivor
    assert r.answer == "150 mg" and r.answer_node == "second_opinion"


def test_nothing_to_verify_is_skipped_not_called(cfg):
    c = fakes(large_llm=Fake("large_llm", error="HTTP 503"))
    r = Executor(cfg, c).run(graph(cfg, **HIGH), log=False)
    assert r.status == "failed" and c["verifier"].calls == []
    assert next(t for t in r.trace if t.node_id == "verify").skip_reason.startswith("nothing to verify")


def test_verifier_rejection_prefers_other_model(cfg):
    c = fakes(large_llm=Fake("large_llm", "400 mg", 2000, 0.004, model="L", self_confidence=0.9),
              verifier=Fake("verifier", "incorrect", 800, 0.0005, verdict="incorrect", score=0.1))
    r = Executor(cfg, c).run(graph(cfg, **VHIGH), log=False)
    assert r.answer == "150 mg" and r.answer_node == "second_opinion"
    assert r.candidates["answer"]["score"] < r.candidates["second_opinion"]["score"]


# ------------------------------------------------------------ output + log
def test_result_is_json_and_logged(cfg):
    r = Executor(cfg, fakes()).run(graph(cfg, **HIGH))
    d = json.loads(json.dumps(r.to_dict()))
    assert {"trace", "budget", "graph", "estimate", "budget_exhausted", "total_cost_usd"} <= set(d)
    rec = RunLogger(cfg.log_path).read()[-1]
    assert all(k in rec for k in REQUIRED) and rec["path"] == ["rag", "large_llm", "verifier"]
    assert rec["models_used"] == ["large-m", "ver-m"] and rec["budget_exhausted"] is False


def test_integration_with_real_components_in_mock_mode(cfg):
    q = "Who leads the team that owns Helix Orbit Max?"
    g = GraphBuilder(cfg).build(q, ComplexityEstimator(cfg).estimate(q))
    r = Executor(cfg).run(g, log=False)
    assert r.answer == "Ines Moreau" and r.path == ["rag", "large_llm"] and r.total_cost_usd > 0
