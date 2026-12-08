"""api.py: OpenAI-compatible POST /v1/chat/completions, GET /health, GET /metrics, request limits and the timeout."""
from __future__ import annotations

import base64
import json
import threading
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import api
from config import load_config

KENYA = "What is the capital of Kenya?"
DOCS = "What is the refund window for Helix Atlas Pro?"


@pytest.fixture(scope="module")
def comps():
    from components import build_components

    return build_components(load_config("mock"), prefer_chroma=False)


def client(comps, **api_settings) -> TestClient:
    cfg = load_config("mock")
    cfg.api = replace(cfg.api, **api_settings)
    return TestClient(api.create_app(cfg, comps))


def ask(c: TestClient, text: str, **extra):
    return c.post("/v1/chat/completions", json={"model": "neuroroute",
                                                "messages": [{"role": "user", "content": text}], **extra})


def error_of(r) -> dict:
    body = r.json()
    assert set(body) == {"error"} and {"message", "type", "param", "code"} <= set(body["error"])
    return body["error"]


# ----------------------------------------------------------------- the OpenAI contract
def test_chat_completion_has_the_openai_shape_and_the_neuroroute_field(comps):
    r = ask(client(comps), DOCS)
    assert r.status_code == 200
    b = r.json()
    assert b["object"] == "chat.completion" and b["id"].startswith("chatcmpl-") and isinstance(b["created"], int)
    assert b["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "45 days"},
                             "logprobs": None, "finish_reason": "stop"}]
    u = b["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] > 0
    nr = b["neuroroute"]
    assert {"path", "confidence", "cost_usd", "latency_ms", "escalated", "escalations", "status"} <= set(nr)
    assert nr["path"][0] == "rag" and nr["cost_usd"] > 0 and nr["latency_ms"] > 0 and nr["simulated"] is True
    if nr["escalated"]:
        e = nr["escalations"][0]
        assert {"from_tier", "to_tier", "trigger", "reason", "detail"} <= set(e) and e["reason"].endswith(".")


def test_the_official_openai_client_works_against_it(comps):
    openai = pytest.importorskip("openai")
    oc = openai.OpenAI(base_url="http://testserver/v1", api_key="unused", http_client=client(comps))
    r = oc.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": KENYA}], temperature=0.3)
    assert r.choices[0].message.content == "Nairobi"
    assert r.model_extra["neuroroute"]["requested_model"] == "gpt-4o" and r.usage.total_tokens > 0
    with pytest.raises(openai.BadRequestError) as e:
        oc.chat.completions.create(model="x", messages=[{"role": "system", "content": "only a system message"}])
    assert "role 'user'" in str(e.value)


def test_the_last_user_message_is_routed_and_other_fields_are_ignored(comps):
    r = client(comps).post("/v1/chat/completions", json={
        "model": "anything", "temperature": 0.9, "top_p": 0.5, "max_tokens": 9, "user": "u1",
        "messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"},
                     {"role": "assistant", "content": "Hello"}, {"role": "user", "content": KENYA}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "Nairobi"


def test_content_parts_and_a_data_url_image(comps):
    from ui.view import DEMO_IMAGE

    data = base64.b64encode(DEMO_IMAGE.read_bytes()).decode()
    r = client(comps).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is the total on this receipt?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}]}]})
    assert r.status_code == 200
    b = r.json()
    assert b["choices"][0]["message"]["content"] == "19.93" and "vision" in b["neuroroute"]["path"]


def test_budget_caps_pass_through(comps):
    r = ask(client(comps), KENYA, neuroroute={"max_cost_usd": 0.000001})
    nr = r.json()["neuroroute"]
    assert r.status_code == 200 and nr["status"] == "budget_limited" and nr["budget_limited"] and nr["budget_notes"]


# ----------------------------------------------------------------- bad requests
@pytest.mark.parametrize("body, needle", [
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "system", "content": "x"}]}, "role 'user'"),
    ({"messages": [{"role": "user", "content": "   "}]}, "no text"),
    ({"messages": [{"role": "user", "content": KENYA}], "stream": True}, "streaming"),
    ({"messages": [{"role": "user", "content": KENYA}], "n": 2}, "n=1"),
    ({"messages": [{"role": "robot", "content": KENYA}]}, "invalid request"),
    ({"messages": [{"role": "user", "content": KENYA}], "neuroroute": {"max_cost_usd": -1}}, "invalid request"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x.y/a.png"}},
                                                {"type": "text", "text": "what?"}]}]}, "remote URLs"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {
        "url": "data:image/png;base64,@@@notbase64"}}, {"type": "text", "text": "what?"}]}]}, "base64"),
])
def test_bad_requests_get_400_in_openai_error_shape(comps, body, needle):
    r = client(comps).post("/v1/chat/completions", json=body)
    assert r.status_code == 400, r.text
    e = error_of(r)
    assert e["type"] == "invalid_request_error" and needle in e["message"]


def test_malformed_json_is_400(comps):
    r = client(comps).post("/v1/chat/completions", content=b'{"messages": [', headers={"content-type": "application/json"})
    assert r.status_code == 400 and error_of(r)["type"] == "invalid_request_error"


# ----------------------------------------------------------------- limits
def test_body_over_the_limit_is_413_by_content_length(comps):
    c = client(comps, max_body_bytes=2_000)
    r = ask(c, "x" * 3_000)
    assert r.status_code == 413 and error_of(r)["code"] == "request_too_large"
    assert ask(c, KENYA).status_code == 200                       # small requests still pass
    assert c.get("/metrics").json()["requests"]["POST /v1/chat/completions 413"] == 1


def test_body_over_the_limit_is_413_without_content_length(comps):
    c = client(comps, max_body_bytes=2_000)
    payload = json.dumps({"messages": [{"role": "user", "content": "y" * 5_000}]}).encode()

    def chunks():                                                  # chunked: no Content-Length header
        for i in range(0, len(payload), 500):
            yield payload[i:i + 500]

    r = c.post("/v1/chat/completions", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413 and error_of(r)["code"] == "request_too_large"


def test_message_count_question_length_and_image_size_limits(comps):
    c = client(comps, max_messages=3, max_query_chars=50, max_image_bytes=100)
    msgs = [{"role": "user", "content": KENYA}] * 4
    r = c.post("/v1/chat/completions", json={"messages": msgs})
    assert r.status_code == 400 and error_of(r)["code"] == "too_many_messages"
    r = ask(c, "z" * 51)
    assert r.status_code == 400 and error_of(r)["code"] == "question_too_long"
    big = base64.b64encode(b"\x89PNG" + b"0" * 400).decode()
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{big}"}}]}]})
    assert r.status_code == 413 and error_of(r)["code"] == "image_too_large"


def test_timeout_is_504_and_frees_its_slot_when_the_work_ends(comps, monkeypatch):
    import pipeline

    real = pipeline.NeuroRoute.run
    started = threading.Event()

    def slow(self, *a, **k):
        started.set()
        time.sleep(1.0)
        return real(self, *a, **k)

    monkeypatch.setattr(pipeline.NeuroRoute, "run", slow)
    c = client(comps, timeout_s=0.3, max_concurrent=1)
    t0 = time.monotonic()
    r = ask(c, KENYA)
    assert r.status_code == 504 and error_of(r)["type"] == "timeout_error" and time.monotonic() - t0 < 0.9
    assert c.get("/metrics").json()["timeouts"] == 1
    assert ask(c, KENYA).status_code == 429                    # the abandoned work still holds the only slot
    time.sleep(1.2)                                            # ... until it really ends
    monkeypatch.setattr(pipeline.NeuroRoute, "run", real)
    assert ask(c, KENYA).status_code == 200


def test_router_is_given_the_timeout_as_its_latency_cap(comps, monkeypatch):
    import pipeline

    seen = {}
    real = pipeline.NeuroRoute.run

    def spy(self, *a, **k):
        seen.update(k)
        return real(self, *a, **k)

    monkeypatch.setattr(pipeline.NeuroRoute, "run", spy)
    ask(client(comps, timeout_s=12.0), KENYA, neuroroute={"max_latency_ms": 60_000, "max_cost_usd": 0.01})
    assert seen["max_latency_ms"] == 12_000 and seen["max_cost_usd"] == 0.01


def test_too_many_requests_in_flight_is_429(comps, monkeypatch):
    import pipeline

    gate, inside = threading.Event(), threading.Event()
    real = pipeline.NeuroRoute.run

    def held(self, *a, **k):
        inside.set()
        gate.wait(5)
        return real(self, *a, **k)

    monkeypatch.setattr(pipeline.NeuroRoute, "run", held)
    c = client(comps, max_concurrent=1)
    first = {}
    th = threading.Thread(target=lambda: first.update(r=ask(c, KENYA)))
    th.start()
    assert inside.wait(5)
    r = ask(c, KENYA)
    assert r.status_code == 429 and error_of(r)["type"] == "rate_limit_error"
    gate.set()
    th.join(10)
    assert first["r"].status_code == 200


# ----------------------------------------------------------------- health and metrics
def test_health(comps):
    h = client(comps).get("/health").json()
    assert h["status"] == "ok" and h["mode"] == "mock" and h["simulated"] is True and h["limits"]["timeout_s"] > 0


def test_metrics_count_routes_cost_and_p95(comps):
    c = client(comps)
    for q in (KENYA, KENYA, DOCS):
        assert ask(c, q).status_code == 200
    ask(c, "")                                                 # a 400: counted as a request, not a query
    m = c.get("/metrics").json()
    assert m["queries"] == 3 and sum(v["queries"] for v in m["routes"].values()) == 3
    assert sum(m["paths"].values()) == 3 and m["requests"]["POST /v1/chat/completions 200"] == 3
    assert m["requests"]["POST /v1/chat/completions 400"] == 1
    assert m["avg_cost_usd"] > 0 and m["p95_latency_ms"] >= m["avg_latency_ms"] > 0
    for v in m["routes"].values():
        assert v["avg_cost_usd"] > 0 and v["p95_latency_ms"] > 0


def test_p95_is_nearest_rank():
    assert api.p95([]) is None
    assert api.p95([5.0]) == 5.0
    assert api.p95(range(1, 101)) == 95.0
    assert api.p95(range(1, 21)) == 19.0


def test_requests_are_logged_to_runs_jsonl(comps, tmp_path):
    from logger import RunLogger

    cfg = load_config("mock")
    cfg.log_path = tmp_path / "runs.jsonl"
    c = TestClient(api.create_app(cfg, comps))
    assert ask(c, KENYA).status_code == 200
    assert list(RunLogger(cfg.log_path).dataframe()["query"]) == [KENYA]


def test_importing_api_loads_no_models():
    import importlib

    mod = importlib.reload(api)
    assert "app" not in vars(mod)
