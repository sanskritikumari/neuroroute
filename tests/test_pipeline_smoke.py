"""Full pipeline smoke test in mock mode: neuroroute(query) end to end on five kinds of query."""
from __future__ import annotations

import pytest

from components import build_components
from config import load_config
from pipeline import NeuroRouteResult, neuroroute

QUERIES = [
    ("easy", "What is the capital of Kenya?", "Nairobi"),
    ("easy", "What is the chemical symbol for gold?", "Au"),
    ("rag", "What is the refund window for Helix Atlas Pro?", "45 days"),
    ("math", "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?", "459"),
    ("high-risk", "What is the maximum daily dose of Zorvatin for adults?", "150 mg"),
]


@pytest.fixture(scope="module")
def setup() -> tuple:
    cfg = load_config("mock")
    return cfg, build_components(cfg, prefer_chroma=False)


@pytest.mark.parametrize("kind,query,expected", QUERIES, ids=[f"{k}:{q[:20]}" for k, q, _ in QUERIES])
def test_neuroroute_end_to_end(setup: tuple, kind: str, query: str, expected: str) -> None:
    cfg, comps = setup
    r = neuroroute(query, cfg=cfg, components=comps, log=False)
    assert isinstance(r, NeuroRouteResult) and r.simulated
    assert r.answer == expected and r.status != "failed"
    assert r.path and r.models_used and r.trace and r.steps
    assert 0 <= r.confidence <= 1 and r.total_cost_usd > 0 and r.total_latency_ms > 0
    assert r.escalations[-1]["escalate"] is False                       # the run ended with a stop decision
    if kind == "rag":
        assert "rag" in r.path
    if kind == "math":
        assert "calculator" in r.path
    if kind == "high-risk":
        assert r.risk_tier == "high" and "verifier" in r.path
        assert r.final_tier == "multi_verify" and (r.escalated or r.planned_jump)   # planned there up front by default


def test_every_run_is_logged(setup: tuple, tmp_path) -> None:
    from logger import RunLogger

    cfg, comps = setup
    cfg.log_path = tmp_path / "runs.jsonl"
    neuroroute("What is the capital of Kenya?", cfg=cfg, components=comps, gold="Nairobi")
    df = RunLogger(cfg.log_path).dataframe()
    assert len(df) == 1 and bool(df.iloc[0]["correct"]) and df.iloc[0]["path"] == "small_llm"
    for col in ("path", "models_used", "confidence", "latency_ms", "cost_usd", "escalated"):
        assert col in df
