"""Semantic cache: near-identical low-risk questions answered at cost 0; high-risk never cached."""
import time
from types import SimpleNamespace

import pytest

from components import semantic_cache as SC
from config import load_config


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE", "true")
    monkeypatch.setenv("SEMANTIC_CACHE_EMBEDDER", "hash")       # deterministic, no download
    monkeypatch.setenv("SEMANTIC_CACHE_PATH", str(tmp_path / "sc.sqlite"))
    SC._CACHES.clear()
    return load_config("mock")


def fake_result(**kw):
    base = dict(answer="Nairobi", status="answered", met_threshold=True, risk=0.1, risk_tier="low",
                risk_category="none", final_tier="small", confidence=0.9, total_cost_usd=0.0002,
                total_latency_ms=400.0, needs_human_review=False, budget_limited=False, cache_hit=None)
    base.update(kw)
    return SimpleNamespace(**base)


# ----------------------------------------------------------------- unit
def test_paraphrase_hits_and_reports_similarity(cfg):
    c = SC.SemanticCache(cfg)
    assert c.store("What is the capital of Kenya?", fake_result())
    hit, why = c.lookup("what's the capital of kenya", 0.1)
    assert why == "hit" and hit.answer == "Nairobi" and hit.similarity >= 0.95 and hit.hits == 1
    assert hit.original_cost_usd == pytest.approx(0.0002) and hit.embedder == "hash"


def test_unrelated_query_misses(cfg):
    c = SC.SemanticCache(cfg)
    c.store("What is the capital of Kenya?", fake_result())
    hit, why = c.lookup("What is the boiling point of water at sea level?", 0.1)
    assert hit is None and "similarity" in why


@pytest.mark.parametrize("stored,asked", [
    ("What is the warranty period for the Helix Atlas Pro 2 in the European Union region?",
     "What is the warranty period for the Helix Atlas Pro 3 in the European Union region?"),
    ("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?",
     "A shop sells 12 boxes at $19 each and 7 boxes at $35 each. What is the total revenue in dollars?"),
    ("Is the Helix Atlas Pro allowed in carry-on luggage?", "Is the Helix Atlas Pro not allowed in carry-on luggage?"),
])
def test_entity_guard_blocks_one_token_changes(cfg, stored, asked):
    c = SC.SemanticCache(cfg)
    c.store(stored, fake_result(answer="X"))
    assert float(c.embedder.embed(stored) @ c.embedder.embed(asked)) >= 0.95 or "not" in asked   # embeddings alone would hit
    hit, why = c.lookup(asked, 0.1)
    assert hit is None and "different" in why


def test_high_risk_query_is_never_looked_up(cfg):
    c = SC.SemanticCache(cfg)
    c.store("What is the capital of Kenya?", fake_result())
    hit, why = c.lookup("What is the capital of Kenya?", cfg.escalation.risk_gate)
    assert hit is None and "never answered from the cache" in why


@pytest.mark.parametrize("kw,why", [
    (dict(risk=0.7, risk_tier="high"), "high-risk"), (dict(risk_tier="high", risk=0.3), "high-risk"),
    (dict(status="needs_human_review", needs_human_review=True), "status"),
    (dict(met_threshold=False), "threshold"), (dict(budget_limited=True), "budget"), (dict(answer=""), "no answer"),
])
def test_unsafe_results_are_not_stored(cfg, kw, why):
    c = SC.SemanticCache(cfg)
    ok, reason = c.storable(fake_result(**kw))
    assert not ok and why in reason
    assert not c.store("What is the capital of Kenya?", fake_result(**kw)) and len(c) == 0


def test_image_questions_are_not_stored(cfg):
    c = SC.SemanticCache(cfg)
    assert not c.store("What does this receipt total?", fake_result(), has_image=True) and len(c) == 0


def test_entries_expire(cfg, monkeypatch):
    c = SC.SemanticCache(cfg)
    c.store("What is the capital of Kenya?", fake_result())
    real = time.time
    monkeypatch.setattr(SC.time, "time", lambda: real() + cfg.semantic_cache.ttl_s + 10)
    hit, why = c.lookup("What is the capital of Kenya?", 0.1)
    assert hit is None and why == "expired"


def test_lru_eviction(cfg):
    cfg.semantic_cache.max_entries = 2
    c = SC.SemanticCache(cfg)
    for city in ("Kenya", "Peru", "Chile"):
        c.store(f"What is the capital of {city}?", fake_result(answer=city))
    assert len(c) == 2


def test_entries_do_not_cross_modes_or_models(cfg, monkeypatch):
    SC.SemanticCache(cfg).store("What is the capital of Kenya?", fake_result())
    live = load_config("live")
    assert len(SC.SemanticCache(live)) == 0                       # another mode: other scope
    other = load_config("mock")
    from dataclasses import replace
    other.large = replace(other.large, model="some-other-large-model")
    assert len(SC.SemanticCache(other)) == 0                      # another model: other fingerprint
    assert len(SC.SemanticCache(load_config("mock"))) == 1


def test_disabled_returns_no_cache(monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE", "false")
    assert SC.semantic_cache_for(load_config("mock")) is None


# ----------------------------------------------------------------- pipeline
def test_pipeline_repeat_costs_zero_and_is_logged(cfg, tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    nr = NeuroRoute(cfg, logger=RunLogger(tmp_path / "runs.jsonl"))
    first = nr.run("What is the capital of Kenya?", gold="Nairobi")
    assert first.cache_hit is None and first.total_cost_usd > 0 and first.status == "answered"
    again = nr.run("what is the capital of kenya", gold="Nairobi")
    assert again.cache_hit is not None and again.total_cost_usd == 0.0 and again.answer == first.answer
    assert again.final_tier == "semantic_cache" and again.path == ["semantic_cache"] and again.steps == []
    assert again.models_used == [] and again.correct is True
    assert again.cache_hit["original_cost_usd"] == pytest.approx(first.total_cost_usd)
    recs = [r for r in RunLogger(tmp_path / "runs.jsonl").read() if r.get("type") == "run"]
    assert recs[-1]["cache_hit"]["similarity"] >= 0.95 and recs[-1]["cost_usd"] == 0.0


def test_pipeline_never_caches_high_risk(cfg, tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    nr = NeuroRoute(cfg, logger=RunLogger(tmp_path / "runs.jsonl"))
    q = "Can I take ibuprofen with warfarin?"
    a, b = nr.run(q), nr.run(q)
    assert a.risk >= cfg.escalation.risk_gate and b.cache_hit is None and b.total_cost_usd > 0
    assert len(SC.semantic_cache_for(cfg)) == 0


def test_pipeline_cache_can_be_turned_off_per_call(cfg, tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    nr = NeuroRoute(cfg, logger=RunLogger(tmp_path / "runs.jsonl"))
    nr.run("What is the capital of Kenya?")
    r = nr.run("What is the capital of Kenya?", use_semantic_cache=False)
    assert r.cache_hit is None and r.total_cost_usd > 0


def test_benchmark_systems_bypass_the_cache(cfg):
    from eval.baselines import build_systems

    from components import build_components

    nr_sys = build_systems(cfg, build_components(cfg), ["neuroroute"])["neuroroute"]
    assert nr_sys.cfg.semantic_cache.enabled is False


# ----------------------------------------------------------------- API
def test_api_reports_cache_hit_and_metrics(cfg, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import api

    monkeypatch.setenv("RUNS_LOG", str(tmp_path / "api_runs.jsonl"))
    client = TestClient(api.create_app(cfg))
    body = {"model": "neuroroute", "messages": [{"role": "user", "content": "What is the capital of Kenya?"}]}
    first = client.post("/v1/chat/completions", json=body).json()
    second = client.post("/v1/chat/completions", json=body).json()
    assert first["neuroroute"]["cache_hit"] is None
    ch = second["neuroroute"]["cache_hit"]
    assert ch["similarity"] >= 0.95 and second["neuroroute"]["cost_usd"] == 0.0
    assert second["choices"][0]["message"]["content"] == first["choices"][0]["message"]["content"]
    m = client.get("/metrics").json()
    assert m["semantic_cache"]["hits"] == 1 and m["routes"]["semantic_cache"]["avg_cost_usd"] == 0.0
    assert m["semantic_cache"]["saved_usd"] == pytest.approx(first["neuroroute"]["cost_usd"], rel=1e-3)
