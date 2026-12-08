"""Failover on rate limits / outages, demo-mode replay, and the health check (all offline)."""
from __future__ import annotations

import sys
import time

import pytest

from components import build_components
from components import providers as P
from config import load_config
from pipeline import NeuroRoute
from ui.demo import DemoCache, api_failure, clean_for_recording, demo_example, demo_key, fallbacks_used, run_with_deadline
from ui.view import ALL_EXAMPLES, EXAMPLES


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("FAILOVER_ENABLED", "true")
    return load_config("mock")


@pytest.fixture
def comps(cfg):
    return build_components(cfg, prefer_chroma=False)


# ----------------------------------------------------------------- failover
def test_rate_limit_fails_over_and_cools_down(cfg, comps):
    P.simulate("groq", "rate_limit")
    r = NeuroRoute(cfg, comps).run("What is the capital of Kenya?", log=False).to_dict()
    assert r["answer"] == "Nairobi"
    fb = fallbacks_used(r)
    assert fb and "groq/openai/gpt-oss-20b → gemini/gemini-3.5-flash" in fb[0]
    assert P.cooling_down("groq") > 50 and P.EVENTS
    P.simulate("groq", None)                          # recovered, but still cooling down → still routed to gemini
    r2 = NeuroRoute(cfg, comps).run("What is the capital of Kenya?", log=False).to_dict()
    assert "cooling down" in fallbacks_used(r2)[0]


def test_outage_fails_over_when_on_errors(cfg, comps):
    P.simulate("gemini", "down")
    r = NeuroRoute(cfg, comps).run("Who leads the team that owns Helix Orbit Max?", log=False).to_dict()
    assert r["answer"] and any("gemini" in f and "groq" in f for f in fallbacks_used(r))


def test_both_down_is_a_clean_failure(cfg, comps):
    P.simulate("groq", "down")
    P.simulate("gemini", "down")
    r = NeuroRoute(cfg, comps).run("What is the capital of Kenya?", log=False).to_dict()
    assert r["status"] == "failed" and "simulated outage" in api_failure(r)


def test_config_errors_are_not_hidden_by_failover(cfg, monkeypatch):
    from components.providers import FailoverProvider, ProviderError

    calls = []

    def bad_key(self, spec, *a, **k):
        calls.append(spec.provider)
        raise ProviderError("HTTP 401: invalid api key")

    monkeypatch.setattr(FailoverProvider, "_call", bad_key)
    with pytest.raises(ProviderError):
        FailoverProvider(cfg).complete(cfg.small, "s", "u")
    assert calls == ["groq"]                            # no fallback attempt on a 401


def test_no_fallback_without_the_other_key(monkeypatch):
    monkeypatch.setenv("FAILOVER_ENABLED", "true")
    c = load_config("mock")
    c.mode, c.gemini_api_key = "live", ""
    assert P.fallback_spec(c.small, c) is None
    c.gemini_api_key = "x"
    assert P.fallback_spec(c.small, c).provider == "gemini"


def test_post_json_fails_fast_on_429(monkeypatch):
    import requests

    class R:
        status_code, text, headers = 429, "slow down", {"retry-after": "7"}

    n = {"calls": 0}

    def fake_post(*a, **k):
        n["calls"] += 1
        return R()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(P.RateLimited) as e:
        P.post_json("u", {}, {}, 5, load_config("mock"), fail_fast_429=True)
    assert e.value.retry_after == 7.0 and n["calls"] == 1


# ----------------------------------------------------------------- demo cache
def test_demo_cache_roundtrip_and_keys(tmp_path):
    ex = ALL_EXAMPLES[-1]
    c = DemoCache(tmp_path)
    c.save(ex["query"], ex["image"], {"answer": "19.93", "trace": []}, {"cost_usd": 1, "latency_ms": 2, "source": "x"}, "live")
    assert c.load("  what is the TOTAL on this receipt ", ex["image"], "live")["result"]["answer"] == "19.93"
    assert c.load(ex["query"], ex["image"], "mock") is None                   # modes never mix
    assert c.load(ex["query"], None, "live") is None                           # the image is part of the key
    copy = tmp_path / "upload.png"
    copy.write_bytes(open(ex["image"], "rb").read())
    assert demo_key(ex["query"], str(copy), "live") == demo_key(ex["query"], ex["image"], "live")
    assert demo_example(ex["query"], str(copy))["label"] == ex["label"]
    assert demo_example("something else", None) is None
    st = c.status("live")
    assert sum(r["recorded"] for r in st) == 1 and len(st) == len(ALL_EXAMPLES)


def test_run_with_deadline():
    assert run_with_deadline(lambda: 5, 1) == (5, None)
    v, err = run_with_deadline(lambda: time.sleep(3), 0.2)
    assert v is None and "timed out" in err
    v, err = run_with_deadline(lambda: 1 / 0, 1)
    assert "ZeroDivisionError" in err


def test_api_failure_and_recording_rules():
    ok = {"answer": "x", "status": "answered", "trace": [{"error": None, "metadata": {}}]}
    assert api_failure(ok) is None and clean_for_recording(ok)
    partial = {"answer": "x", "status": "answered", "trace": [{"error": "HTTP 429", "metadata": {}}]}
    assert api_failure(partial) is None and not clean_for_recording(partial)      # usable, but not worth replaying
    dead = {"answer": "", "status": "failed", "trace": [{"error": "verifier odd"}, {"error": "HTTP 503: down"}]}
    assert api_failure(dead) == "HTTP 503: down"
    fb = {"answer": "x", "status": "answered",
          "trace": [{"node_id": "answer", "status": "ok", "error": None, "metadata": {"fallback": "groq → gemini"}}]}
    assert not clean_for_recording(fb)


# ----------------------------------------------------------------- app demo mode
@pytest.fixture
def app(monkeypatch):
    import runpy

    from config import ROOT
    from tests import st_stub as st

    st.reset()
    monkeypatch.setitem(sys.modules, "streamlit", st.module())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("FAILOVER_ENABLED", "true")
    monkeypatch.setenv("DEMO_MODE", "1")                 # these tests are about demo-mode replay

    def run(clicks=(), **choices):
        st.CHOICES.update({"Mode": "mock", **choices})
        st.CLICKS.clear()
        st.CLICKS.update(clicks)
        st.CALLS.clear()
        st.run_app(ROOT / "app.py")
        return st.texts()
    return run


def key(prefix):
    return "ex_" + next(e["label"] for e in EXAMPLES if e["label"].startswith(prefix))


def test_clean_run_records_then_outage_replays(app):
    out = app(clicks={key("🪜")})
    assert "Paris" in out and "REPLAY" not in out
    out = app(clicks={key("🪜")}, **{"Rehearse a failure": "Both providers down"})
    assert "REPLAY" in out and "Paris" in out and "simulated outage" in out


def test_outage_without_recording_shows_failure(app):
    out = app(clicks={key("📄")}, **{"Rehearse a failure": "Both providers down"})
    assert "Live API unavailable" in out and "health_check" in out


def test_outage_on_free_text_query_is_not_replayed(app):
    from tests import st_stub as st

    app(clicks={key("🪜")})
    st.session_state["query"] = "What is the capital of Kenya?"         # not a demo card: never replayed
    out = app(clicks={"Route it ✦"}, **{"Rehearse a failure": "Both providers down"})
    assert "Live API unavailable" in out and "example queries only" in out


def test_rate_limit_shows_fallback_banner(app):
    out = app(clicks={key("🪜")}, **{"Rehearse a failure": "Groq rate-limited"})
    assert "FALLBACK" in out and "Paris" in out and "REPLAY" not in out


def test_slow_api_hits_deadline_and_replays(app):
    app(clicks={key("🪜")})
    t0 = time.time()
    out = app(clicks={key("🪜")}, **{"Rehearse a failure": "Everything slow", "Live deadline (s)": 1})
    assert "REPLAY" in out and "timed out after 1s" in out and time.time() - t0 < 10


# ----------------------------------------------------------------- health check
def test_healthcheck_mock(tmp_path, capsys):
    from scripts.health_check import main

    code = main(["--mock", "--json", str(tmp_path / "hc.json")])
    import json

    rep = json.loads((tmp_path / "hc.json").read_text())
    groups = {c["group"] for c in rep["checks"]}
    assert {"environment", "keys", "network", "models", "failover", "components", "demo", "cache",
            "demo mode"} <= groups
    assert sum(c["group"] == "demo" for c in rep["checks"]) == len(ALL_EXAMPLES)
    recorded = [c for c in rep["checks"] if c["group"] == "cache" and c["status"] == "ok"]
    assert len(recorded) == len(ALL_EXAMPLES)                 # all of them, the capped Budget-limited card included
    for c in rep["checks"]:                                    # keys, cache and the six demo queries: PASS or FAIL only
        if c["group"] in ("keys", "cache", "demo mode") or (c["group"] == "demo" and "(extra)" not in c["name"]):
            assert c["status"] in ("ok", "fail"), c
    assert rep["demo_mode_ready"] is True
    printed = capsys.readouterr().out
    assert "PASS  DEMO_MODE=1 demo" in printed and "✅" not in printed
    streamlit_missing = any(c["name"] == "streamlit" and c["status"] == "fail" for c in rep["checks"])
    assert code == (1 if streamlit_missing else 0) or rep["verdict"] != "NOT READY"


def test_healthcheck_explains_errors():
    from scripts.health_check import explain

    assert explain("HTTP 401: bad") == "invalid or unauthorised API key"
    assert explain("HTTP 404: model x does not exist").startswith("model not found")
    assert explain("failed after 4 attempts: HTTP 429: x") == "rate-limited right now"


def test_primary_is_retried_then_the_secondary_answers(monkeypatch):
    """Over real HTTP code paths: Groq returns 503 on every attempt; after max_retries + 1 tries the call goes to
    Gemini, the secondary, and its answer is returned with the fallback recorded."""
    import requests

    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("FAILOVER_ENABLED", "true")             # the suite's conftest turns failover off
    monkeypatch.setenv("FAILOVER_ON_ERRORS", "true")
    monkeypatch.setenv("LLM_CACHE", "false")
    cfg = load_config("live")
    calls = {"groq": 0, "gemini": 0}

    class Resp:
        def __init__(self, status, body):
            self.status_code, self._body, self.headers, self.text = status, body, {}, str(body)

        def json(self):
            return self._body

    def post(url, headers=None, json=None, timeout=None):
        if "groq" in url:
            calls["groq"] += 1
            return Resp(503, {"error": "overloaded"})
        calls["gemini"] += 1
        return Resp(200, {"candidates": [{"content": {"parts": [{"text": '{"answer": "Paris", "confidence": 0.9}'}]}}],
                          "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 8}})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(P.time, "sleep", lambda s: None)          # skip the backoff waits
    P.COOLDOWN.clear()
    r = P.get_provider(cfg.small, cfg).complete(cfg.small, "sys", "What is the capital of Kenya?")
    assert cfg.small.provider == "groq" and calls["groq"] == cfg.retry.max_retries + 1 and calls["gemini"] == 1
    assert "Paris" in r.text and r.provider == "gemini" and r.fallback.startswith("groq/")
    assert "failed after" in r.fallback


# ----------------------------------------------------------------- DEMO_MODE=1: network gone, cached answers
def test_demo_mode_is_off_unless_asked(app, monkeypatch):
    """Without DEMO_MODE the sidebar toggle starts off: an outage on a demo card shows the failure, not a replay."""
    app(clicks={key("🪜")})
    monkeypatch.delenv("DEMO_MODE")
    out = app(clicks={key("🪜")}, **{"Rehearse a failure": "Both providers down"})
    assert "REPLAY" not in out and "Live API unavailable" in out and "Turn on demo mode" in out


def test_replay_shows_the_cached_badge(app):
    app(clicks={key("🪜")})
    out = app(clicks={key("🪜")}, **{"Rehearse a failure": "Both providers down"})
    assert "REPLAY" in out and "cached" in out


def test_network_probe_reports_unreachable(monkeypatch):
    import socket

    from ui import demo

    def refuse(*_a, **_k):
        raise OSError("no route")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.setattr(socket, "create_connection", refuse)
    demo.reset_network_probe()
    ok, why = demo.network_ok({"groq"}, 0.1)
    assert not ok and "api.groq.com" in why and "network error" in why
    demo.reset_network_probe()


def test_capped_demo_card_is_recordable():
    from ui.demo import caps_by_design, clean_for_recording

    budget = next(e for e in EXAMPLES if e.get("caps"))
    capped = {"answer": "Ines Moreau", "status": "budget_limited", "budget_limited": True, "trace": []}
    assert not clean_for_recording(capped)                                    # a caller's cap: never recorded
    assert caps_by_design(budget, dict(budget["caps"])) and clean_for_recording(capped, True)
    assert not caps_by_design(budget, {"max_cost_usd": 0.01})


def test_api_serves_cached_demo_answers_when_the_network_is_down(tmp_path, monkeypatch):
    """DEMO_MODE=1 in live mode with no network: demo questions come from the cache, marked cached; others fail
    cleanly."""
    from fastapi.testclient import TestClient

    from api import create_app
    from config import load_config
    from ui import demo

    cache = demo.DemoCache(tmp_path / "cache")
    ex = EXAMPLES[0]
    cache.save(ex["query"], None, {"query_id": "rec1", "answer": "Ottawa", "status": "answered", "confidence": 0.97,
                                   "threshold": 0.9, "met_threshold": True, "risk": 0.1, "risk_tier": "low",
                                   "final_tier": "small", "total_cost_usd": 0.00008, "total_latency_ms": 400,
                                   "escalated": False, "trace": [], "path": ["small_llm"]},
               {"cost_usd": 0.0024, "latency_ms": 1900, "source": "estimate"}, "live")
    for k, v in {"DEMO_MODE": "1", "LLM_PROVIDER": "live", "GROQ_API_KEY": "gsk_" + "x" * 40,
                 "GEMINI_API_KEY": "AIza" + "x" * 35, "DEMO_CACHE_DIR": str(tmp_path / "cache")}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(demo, "network_ok", lambda *_a, **_k: (False, "network error: test"))
    import api as api_mod
    monkeypatch.setattr(api_mod, "network_ok", lambda *_a, **_k: (False, "network error: test"))
    client = TestClient(create_app(load_config()), raise_server_exceptions=False)
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [{"role": "user", "content": ex["query"]}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "Ottawa"
    assert r.json()["neuroroute"]["cached"]["reason"] == "network error: test"
    monkeypatch.setenv("DEMO_MODE", "0")
    client = TestClient(create_app(load_config()), raise_server_exceptions=False)
    monkeypatch.setattr("components.providers.requests.post", lambda *_a, **_k: (_ for _ in ()).throw(
        __import__("requests").ConnectionError("network error: test")))
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [{"role": "user", "content": ex["query"]}]})
    assert r.status_code in (502, 504) and "error" in r.json()                 # no DEMO_MODE: no cached answer


def test_health_check_offline_uses_the_cache(tmp_path, monkeypatch, capsys):
    """Live mode with the network down: live checks FAIL fast, and DEMO_MODE=1 is reported ready from the cache."""
    import json

    from scripts.health_check import main
    from ui import demo

    main(["--mock", "--json", str(tmp_path / "m.json")])           # records every demo query (mock)
    src, dst = demo.DemoCache(demo.Path(__import__("config").load_config("mock").demo.cache_dir)), \
        demo.DemoCache(tmp_path / "live")
    for ex in ALL_EXAMPLES:                                         # test-only live recordings
        rec = src.load(ex["query"], ex.get("image"), "mock")
        if rec:
            dst.save(ex["query"], ex.get("image"), rec["result"], rec["baseline"], "live")
    for k, v in {"LLM_PROVIDER": "live", "GROQ_API_KEY": "gsk_" + "x" * 40, "GEMINI_API_KEY": "AIza" + "x" * 35,
                 "DEMO_CACHE_DIR": str(tmp_path / "live")}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(demo, "network_ok", lambda *_a, **_k: (False, "network error: test"))
    t0 = time.time()
    code = main(["--no-record", "--json", str(tmp_path / "l.json")])
    rep = json.loads((tmp_path / "l.json").read_text())
    by = {(c["group"], c["name"]): c["status"] for c in rep["checks"]}
    assert code == 1 and by[("network", "providers")] == "fail" and time.time() - t0 < 30
    assert all(by[("demo", e["label"])] == "fail" for e in EXAMPLES)
    assert rep["demo_mode_ready"] is True and "PASS  DEMO_MODE=1 demo" in capsys.readouterr().out


def test_explain_does_not_mistake_a_network_error_for_a_rate_limit():
    from scripts.health_check import explain

    err = "failed after 4 attempts: network error: HTTPSConnectionPool(host='x'): /v1beta/models/m:generateContent"
    assert explain(err).startswith("network error")
