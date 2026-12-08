"""LLM disk cache (components/llm_cache.py) and exponential backoff (components/providers.post_json)."""
from __future__ import annotations

import time
from dataclasses import replace
from email.utils import format_datetime
from datetime import datetime, timedelta, timezone

import pytest

import components.providers as providers
from components import Calculator, SmallLLM
from components.llm_cache import LLMCache, cache_for
from components.providers import FailoverProvider, backoff_wait, post_json, retry_after_s, retryable
from config import RetryPolicy, load_config
from tests.test_components import GROQ_OK, FakeResp, script


@pytest.fixture
def cached_live(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE", "true")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "llm.sqlite"))
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    cfg = load_config("live")
    cfg.retry.backoff_s = cfg.retry.backoff_max_s = 0.0
    return cfg


@pytest.fixture
def cached_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE", "true")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "llm.sqlite"))
    return load_config("mock")


# ----------------------------------------------------------------- the cache
def test_hit_returns_recorded_latency_and_cost(cached_live, monkeypatch):
    calls = []

    def post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        time.sleep(0.15)
        return FakeResp(200, GROQ_OK)

    monkeypatch.setattr(providers.requests, "post", post)
    first = SmallLLM(cached_live).run("What is the capital of Kenya?")
    t0 = time.perf_counter()
    second = SmallLLM(cached_live).run("What is the capital of Kenya?")
    assert (time.perf_counter() - t0) < 0.1 and len(calls) == 1                 # served from disk, no HTTP
    assert first["latency_ms"] >= 150 and second["latency_ms"] == first["latency_ms"]
    assert second["cost_usd"] == first["cost_usd"] > 0
    assert (second["answer"], second["input_tokens"], second["output_tokens"], second["logprobs"]) == \
           (first["answer"], first["input_tokens"], first["output_tokens"], first["logprobs"])
    assert second["metadata"]["cached"] and not first["metadata"]["cached"]
    assert cache_for(cached_live).stats()["hits"] == 1


def test_cache_survives_a_new_process_instance(cached_live, monkeypatch):
    script(monkeypatch, [FakeResp(200, GROQ_OK)])
    SmallLLM(cached_live).run("q")
    fresh = LLMCache(cached_live.llm_cache.path)                                 # what a rerun would open
    assert len(fresh) == 1


def test_key_covers_model_prompt_temperature_sample(cached_live):
    c, s = cached_live, cached_live.small
    k = lambda spec=s, user="u", sample=None: LLMCache.key(c, spec, "sys", user, True, sample)  # noqa: E731
    keys = {k(), k(user="v"), k(spec=replace(s, model="other")), k(spec=replace(s, temperature=0.7), sample=0),
            k(spec=replace(s, temperature=0.7), sample=1), k(spec=replace(s, max_output_tokens=99))}
    assert len(keys) == 6 and k() == k()


def test_samples_cached_per_sample_id_only(cached_live, monkeypatch):
    calls = script(monkeypatch, [FakeResp(200, GROQ_OK) for _ in range(6)])
    hot = replace(cached_live.small, temperature=0.7)
    fp = FailoverProvider(cached_live)
    for sid in (0, 1, 2, 0, 1, 2):
        fp.complete(hot, "sys", "u", sample_id=sid)
    assert len(calls) == 3                                                      # one call per sample id
    fp.complete(hot, "sys", "u")                                                # no sample id at T>0: not cached
    fp.complete(hot, "sys", "u")
    assert len(calls) == 5


def test_errors_and_fallbacks_are_not_cached(cached_live, monkeypatch):
    cached_live.failover.enabled = True
    script(monkeypatch, [FakeResp(429, {}, {"retry-after": "1"}), FakeResp(200, {"candidates": [{"content": {"parts": [
        {"text": '{"answer": "Nairobi", "confidence": 0.9}'}]}}], "usageMetadata": {"promptTokenCount": 9,
                                                                                 "candidatesTokenCount": 3}})])
    r = FailoverProvider(cached_live).complete(cached_live.small, "sys", "u")
    assert r.fallback and len(cache_for(cached_live)) == 0                     # the fallback's reply isn't stored
    providers.reset_health()
    script(monkeypatch, [FakeResp(400, {"error": "bad"})])
    with pytest.raises(providers.ProviderError):
        FailoverProvider(cached_live).complete(cached_live.medium, "sys", "u2")
    assert len(cache_for(cached_live)) == 0


def test_simulated_outage_bypasses_cache(cached_mock):
    fp = FailoverProvider(cached_mock)
    fp.complete(cached_mock.small, "You are a precise assistant", "CONTEXT:\n(none)\n\nQUESTION: q")
    providers.simulate("groq", "down")
    with pytest.raises(providers.ProviderError):
        fp.complete(cached_mock.small, "You are a precise assistant", "CONTEXT:\n(none)\n\nQUESTION: q")


def test_mock_and_live_never_share_entries(cached_mock, cached_live):
    assert LLMCache.key(cached_mock, cached_mock.small, "s", "u", True, None) != \
           LLMCache.key(cached_live, cached_live.small, "s", "u", True, None)


def test_pipeline_rerun_is_identical(cached_mock):
    from components import build_components
    from pipeline import NeuroRoute

    comps = build_components(cached_mock, prefer_chroma=False)
    q = "What is the maximum daily dose of Zorvatin for adults?"
    a = NeuroRoute(cached_mock, comps).run(q, log=False)
    b = NeuroRoute(cached_mock, comps).run(q, log=False)
    assert (a.answer, a.total_cost_usd, a.path, a.confidence) == (b.answer, b.total_cost_usd, b.path, b.confidence)
    # every LLM call replays its recorded latency exactly; only local work (retrieval, the estimator's heuristics,
    # executor overhead: a few ms) is re-measured
    for x, y in zip(a.trace, b.trace):
        if x["component"].endswith("_llm") or x["component"] == "verifier":
            assert x["latency_ms"] == y["latency_ms"] and x["cost_usd"] == y["cost_usd"]
    assert abs(a.total_latency_ms - b.total_latency_ms) <= 0.01 * a.total_latency_ms
    llm = [t for t in b.trace if t["component"].endswith("_llm") and t["status"] == "ok"]
    assert llm and all(t["metadata"].get("cached") for t in llm)


def test_calculator_latency_stays_consistent(cached_live, monkeypatch):
    calls = []

    def post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        time.sleep(0.12)
        return FakeResp(200, {"choices": [{"message": {"content": '{"expression": "12*19 + 7*33"}'}}],
                              "usage": {"prompt_tokens": 50, "completion_tokens": 10}})

    monkeypatch.setattr(providers.requests, "post", post)
    q = "A shop sells twelve crates for nineteen each and seven for thirty-three each. Total?"
    a, b = Calculator(cached_live).run(q), Calculator(cached_live).run(q)
    assert len(calls) == 1 and a["answer"] == b["answer"] == "459"
    assert b["latency_ms"] >= 120 and b["cost_usd"] == a["cost_usd"]


# ----------------------------------------------------------------- backoff
def test_backoff_grows_exponentially_with_jitter_and_cap(monkeypatch):
    rp = RetryPolicy()
    rp.backoff_s, rp.backoff_max_s, rp.jitter = 1.0, 20.0, False
    assert [backoff_wait(n, rp) for n in range(1, 7)] == [1, 2, 4, 8, 16, 20]
    rp.jitter = True
    for n in range(1, 6):
        w = backoff_wait(n, rp)
        assert 0.5 * min(20, 2 ** (n - 1)) <= w <= min(20, 2 ** (n - 1))


def test_retry_after_is_a_floor_and_capped():
    rp = RetryPolicy()
    rp.backoff_s, rp.jitter, rp.retry_after_max_s = 1.0, False, 60.0
    assert backoff_wait(1, rp, retry_after=7) == 7
    assert backoff_wait(1, rp, retry_after=600) == 60
    assert backoff_wait(3, rp, retry_after=0.5) == 4


def test_retry_after_parsing():
    assert retry_after_s("12") == 12.0 and retry_after_s(None) is None and retry_after_s("soon") is None
    when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 <= retry_after_s(when) <= 31


@pytest.mark.parametrize("status,retry", [(429, True), (500, True), (503, True), (529, True), (599, True),
                                          (408, True), (400, False), (401, False), (404, False), (422, False)])
def test_which_statuses_retry(status, retry):
    assert retryable(status, RetryPolicy()) is retry


def test_post_json_backs_off_on_429_and_5xx(monkeypatch):
    cfg = load_config("mock")
    cfg.retry.max_retries, cfg.retry.jitter, cfg.retry.backoff_s = 4, False, 1.0
    sleeps = []
    monkeypatch.setattr(providers.time, "sleep", lambda s: sleeps.append(s))
    script(monkeypatch, [FakeResp(429), FakeResp(529), FakeResp(503, headers={"retry-after": "9"}), FakeResp(502),
                         FakeResp(200, {"ok": True})])
    data, attempts = post_json("u", {}, {}, 5, cfg)
    assert data == {"ok": True} and attempts == 5 and sleeps == [1, 2, 9, 8]


def test_post_json_gives_up_and_never_retries_client_errors(monkeypatch):
    cfg = load_config("mock")
    cfg.retry.max_retries = 2
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    calls = script(monkeypatch, [FakeResp(503)] * 3)
    with pytest.raises(providers.ProviderError, match="failed after 3 attempts"):
        post_json("u", {}, {}, 5, cfg)
    assert len(calls) == 3
    calls = script(monkeypatch, [FakeResp(401)])
    with pytest.raises(providers.ProviderError, match="HTTP 401"):
        post_json("u", {}, {}, 5, cfg)
    assert len(calls) == 1


# ----------------------------------------------------------------- what a run actually spends
def test_spend_ledger_counts_only_calls_that_reach_a_model(cached_live, monkeypatch):
    script(monkeypatch, [FakeResp(200, GROQ_OK)])
    providers.reset_spend()
    first = FailoverProvider(cached_live).complete(cached_live.small, "sys", "u")
    after_first = providers.spend()
    second = FailoverProvider(cached_live).complete(cached_live.small, "sys", "u")      # served from disk
    sp = providers.spend()
    assert after_first["calls"] == 1 and after_first["usd"] == pytest.approx(first.cost_usd) and first.cost_usd > 0
    assert sp["calls"] == 1 and sp["usd"] == after_first["usd"]                  # the rerun added nothing paid
    assert sp["cached_calls"] == 1 and sp["cached_usd"] == pytest.approx(second.cost_usd)


def test_pipeline_rerun_spends_nothing(cached_mock):
    from components import build_components
    from pipeline import NeuroRoute

    comps = build_components(cached_mock, prefer_chroma=False)
    q = "What is the refund window for Helix Atlas Pro?"
    NeuroRoute(cached_mock, comps).run(q, log=False)
    providers.reset_spend()
    NeuroRoute(cached_mock, comps).run(q, log=False)
    sp = providers.spend()
    assert sp["calls"] == 0 and sp["usd"] == 0.0 and sp["cached_calls"] > 0
