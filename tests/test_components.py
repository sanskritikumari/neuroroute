"""Offline tests for the components: shared schema, retries/timeouts, cost, safety."""
from __future__ import annotations

import pytest
import requests

import components.providers as providers
from components import Calculator, LargeLLM, RAG, SmallLLM, Verifier
from components.calculator import UnsafeExpression, rule_extract, safe_eval
from components.rag import chunk_text
from config import cost_usd, load_config

KEYS = {"answer", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "logprobs", "metadata"}


@pytest.fixture
def mock_cfg():
    return load_config("mock")


@pytest.fixture
def live_cfg(monkeypatch):
    """A 'live' config with fake keys and instant backoff (HTTP is faked per test)."""
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    cfg = load_config("live")
    cfg.retry.backoff_s = 0.0
    cfg.retry.backoff_max_s = 0.0
    return cfg


class FakeResp:
    def __init__(self, status: int, body: dict | None = None, headers: dict | None = None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, str(body)

    def json(self):
        return self._body


GROQ_OK = {"choices": [{"message": {"content": '{"answer": "Nairobi", "confidence": 0.9}'},
                        "logprobs": {"content": [{"logprob": -0.01}, {"logprob": -0.2}]}}],
           "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": '{"answer": "Ines Moreau", "confidence": 0.8}'}]},
                             "avgLogprobs": -0.05}],
             "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 12, "thoughtsTokenCount": 40}}


def script(monkeypatch, responses: list):
    """Make requests.post return / raise the given items in order."""
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "json": dict(json or {}), "timeout": timeout})
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(providers.requests, "post", fake_post)
    return calls


# ------------------------------------------------------------ shared schema
@pytest.mark.parametrize("make,ctx", [
    (lambda c: SmallLLM(c), None),
    (lambda c: LargeLLM(c), {"chunks": [{"id": "1", "text": "Team Halcyon is led by Ines Moreau.", "source": "t.md", "similarity": 0.8}]}),
    (lambda c: RAG(c, prefer_chroma=False), {"multi_hop": True}),
    (lambda c: Calculator(c), None),
    (lambda c: Verifier(c), {"answer": "Nairobi"}),
])
def test_every_component_returns_shared_schema(mock_cfg, make, ctx):
    res = make(mock_cfg).run("What is the capital of Kenya?", ctx)
    assert KEYS <= set(res)
    assert isinstance(res["answer"], str) and res["latency_ms"] >= 0 and res["cost_usd"] >= 0
    assert res["metadata"]["component"]


# ------------------------------------------------------------- live providers
def test_groq_parses_tokens_cost_and_logprobs(monkeypatch, live_cfg):
    calls = script(monkeypatch, [FakeResp(200, GROQ_OK)])
    res = SmallLLM(live_cfg).run("What is the capital of Kenya?")
    assert res["answer"] == "Nairobi" and res["metadata"]["self_confidence"] == 0.9
    assert (res["input_tokens"], res["output_tokens"]) == (100, 20)
    assert res["cost_usd"] == pytest.approx(cost_usd(live_cfg.small, 100, 20))
    assert res["logprobs"]["n_tokens"] == 2
    assert calls[0]["timeout"] == live_cfg.small.timeout_s
    assert calls[0]["json"]["model"] == live_cfg.small.model


def test_gemini_counts_thinking_tokens_as_output(monkeypatch, live_cfg):
    script(monkeypatch, [FakeResp(200, GEMINI_OK)])
    res = LargeLLM(live_cfg).run("Who leads the team that owns Helix Orbit Max?")
    assert res["answer"] == "Ines Moreau" and res["output_tokens"] == 52
    assert res["cost_usd"] == pytest.approx(cost_usd(live_cfg.large, 300, 52))
    assert res["logprobs"]["avg"] == -0.05


def test_retries_on_rate_limit_and_timeout(monkeypatch, live_cfg):
    calls = script(monkeypatch, [FakeResp(429, {}, {"retry-after": "0"}), requests.Timeout(), FakeResp(200, GROQ_OK)])
    res = SmallLLM(live_cfg).run("What is the capital of Kenya?")
    assert res["answer"] == "Nairobi" and res["metadata"]["attempts"] == 3 and len(calls) == 3


def test_gives_up_after_max_retries_without_crashing(monkeypatch, live_cfg):
    script(monkeypatch, [FakeResp(503)] * (live_cfg.retry.max_retries + 1))
    res = SmallLLM(live_cfg).run("q")
    assert res["answer"] == "" and "failed after" in res["metadata"]["error"] and res["cost_usd"] == 0


def test_no_retry_on_client_error(monkeypatch, live_cfg):
    calls = script(monkeypatch, [FakeResp(401, {"error": "bad key"})])
    res = SmallLLM(live_cfg).run("q")
    assert "HTTP 401" in res["metadata"]["error"] and len(calls) == 1


def test_unsupported_logprobs_falls_back(monkeypatch, live_cfg):
    from dataclasses import replace

    live_cfg.small = replace(live_cfg.small, request_logprobs=True)
    calls = script(monkeypatch, [FakeResp(400, {"error": "logprobs is not supported"}), FakeResp(200, GROQ_OK)])
    res = SmallLLM(live_cfg).run("q")
    assert res["answer"] == "Nairobi" and "logprobs" in calls[0]["json"] and "logprobs" not in calls[1]["json"]


def test_verifier_parses_verdict(monkeypatch, live_cfg):
    body = {"choices": [{"message": {"content": '{"verdict": "incorrect", "score": 0.1, "reason": "doc says Lima"}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10}}
    script(monkeypatch, [FakeResp(200, body)])
    res = Verifier(live_cfg).verify("Capital of Peru?", "Cusco")
    assert (res["verdict"], res["score"], res["reason"]) == ("incorrect", 0.1, "doc says Lima")
    assert res["metadata"]["passed"] is False


# ------------------------------------------------------------------ calculator
def test_safe_eval_blocks_code():
    assert safe_eval("(347 * 29) - 1204 / 4") == 9762
    for bad in ["__import__('os').system('ls')", "(1).__class__", "2 ** 99", "a + 1", "[1, 2]", "True + 1"]:
        with pytest.raises((UnsafeExpression, SyntaxError)):
            safe_eval(bad)


def test_calculator_rules_then_llm(mock_cfg):
    assert rule_extract("What is 12 times 3 minus 6 divided by 2?") == "12 * 3 - 6 / 2"
    r = Calculator(mock_cfg).run("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. Total revenue?")
    assert r["answer"] == "459" and r["metadata"]["method"] == "llm" and r["input_tokens"] > 0
    assert Calculator(mock_cfg, use_llm=False).run("Capital of France?")["metadata"]["error"]


# ------------------------------------------------------------------------- rag
def test_chunking_and_multi_hop(mock_cfg):
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_text(text, 400, 60)
    assert len(chunks) > 1 and all(len(c) <= 600 for c in chunks)
    r = RAG(mock_cfg, prefer_chroma=False).run("Who leads the team that owns Helix Orbit Max?", {"multi_hop": True})
    assert any(c["source"].startswith("team-") for c in r["metadata"]["chunks"]) and r["metadata"]["hops"] == 2
    assert 0 <= r["metadata"]["top_similarity"] <= 1


# ----------------------------------------------------------------- vision (OCR)
def test_ocr_reads_image_and_feeds_the_answer(tmp_path):
    import shutil

    import pytest
    from PIL import Image, ImageDraw, ImageFont

    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    from components.ocr import OCR
    from config import load_config
    from pipeline import NeuroRoute
    from components import build_components

    img = Image.new("RGB", (640, 200), "white")
    font = ImageFont.load_default(size=32)
    ImageDraw.Draw(img).text((20, 40), "Subtotal 18.45\nTOTAL 19.93", fill="black", font=font)
    p = tmp_path / "r.png"
    img.save(p)
    cfg = load_config("mock")
    r = OCR(cfg).run("what is the total?", {"image_path": str(p)})
    assert "19.93" in r["answer"] and r["metadata"]["chunks"][0]["source"].startswith("image") and r["cost_usd"] == 0
    assert OCR(cfg).run("q", {})["metadata"]["error"] == "no image attached"
    res = NeuroRoute(cfg, build_components(cfg, prefer_chroma=False)).run(
        "What is the total on this receipt?", image_path=str(p), log=False)
    assert res.path[0] == "vision" and res.answer == "19.93"
