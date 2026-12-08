"""NeuroRoute as an OpenAI-compatible HTTP API.

    uvicorn api:app --port 8000          # or: make api

    POST /v1/chat/completions   OpenAI chat-completions request and response, plus a "neuroroute" field in the
                                response: path, final tier, confidence, cost, latency, escalations, status
    GET  /health                liveness and mode (mock = simulated models)
    GET  /metrics               requests per endpoint and status code, queries per route (final tier and path),
                                average cost, p95 latency, escalation and human-review counts, timeouts

Any OpenAI client works by pointing its base URL here:

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    r = client.chat.completions.create(model="neuroroute", messages=[{"role": "user", "content": "Capital of Kenya?"}])
    r.choices[0].message.content                   # "Nairobi"
    r.model_extra["neuroroute"]["path"]            # ["small_llm"]

Routing. NeuroRoute is a single-question router: it answers the LAST user message. Earlier turns and system
messages are accepted (so existing clients work) but not used. An image may be sent as an OpenAI "image_url"
content part holding a data: URL (base64); remote URLs are refused, because the server fetches nothing.
The "model" field is accepted and ignored: NeuroRoute picks the models. Optional extra request field
"neuroroute": {"max_cost_usd": 0.002, "max_latency_ms": 4000} caps the query's budget (see pipeline.py).

Limits (config.ApiConfig, env API_*): request body ≤ 1 MB (413), ≤ 64 messages and ≤ 8,000 characters in the
question (400), image ≤ 5 MB, at most 8 requests in flight (429), and a 30 s timeout (504). The router is given the
timeout as its latency cap, so it stops escalating in time. A request that still times out gets 504 while its
worker thread finishes in the background (Python threads cannot be killed); its result is discarded.
Errors use OpenAI's shape: {"error": {"message", "type", "param", "code"}}.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import os
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Optional, Union

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from components import build_components
from config import Config, load_config
from pipeline import NeuroRoute
from ui.demo import DemoCache, cached_answer, demo_example, network_ok
from ui.view import plain_reason

VERSION = "1.0"


# ----------------------------------------------------------------- request / response models (OpenAI shapes)
class ImageURL(BaseModel):
    url: str


class ContentPart(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["text", "image_url"]
    text: Optional[str] = None
    image_url: Optional[ImageURL] = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Union[str, list[ContentPart], None] = None


class BudgetCaps(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_cost_usd: Optional[float] = Field(None, gt=0)
    max_latency_ms: Optional[float] = Field(None, gt=0)


class ChatCompletionRequest(BaseModel):
    """OpenAI's request. Unknown fields (temperature, top_p, ...) are accepted and ignored, as NeuroRoute sets them."""
    model_config = ConfigDict(extra="ignore")
    model: str = "neuroroute"
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    n: int = 1
    user: Optional[str] = None
    neuroroute: Optional[BudgetCaps] = None


class ApiError(Exception):
    """An error returned in OpenAI's error shape."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error",
                 param: Optional[str] = None, code: Optional[str] = None):
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type_, param, code

    def response(self) -> JSONResponse:
        """This error as an HTTP response in OpenAI's error shape."""
        return JSONResponse(status_code=self.status, content={"error": {
            "message": self.message, "type": self.type, "param": self.param, "code": self.code}})


# ----------------------------------------------------------------- request size limit (ASGI middleware)
class BodyLimit:
    """Refuse request bodies over ``limit`` bytes with 413 before the app sees them: at once by Content-Length when
    the client sends one, otherwise (chunked uploads) by reading the body here, at most ``limit`` bytes, and
    replaying it to the app. Memory per request is bounded by the limit either way."""

    def __init__(self, app: ASGIApp, limit: int, on_reject: Optional[Any] = None):
        self.app, self.limit, self.on_reject = app, limit, on_reject

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.on_reject is not None:                    # never reaches the app: count it here
            self.on_reject(scope.get("method", "?"), scope.get("path", "?"), 413)
        await too_large(self.limit).response()(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and length.isdigit():
            if int(length) > self.limit:
                await self._reject(scope, receive, send)
                return
            await self.app(scope, receive, send)          # declared size within the limit: stream as usual
            return
        body, more = bytearray(), True
        while more:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            body += msg.get("body", b"")
            more = msg.get("more_body", False)
            if len(body) > self.limit:
                await self._reject(scope, receive, send)
                return
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def too_large(limit: int) -> ApiError:
    """The 413 error for a body over ``limit`` bytes."""
    return ApiError(413, f"request body exceeds {limit:,} bytes", code="request_too_large")


# ----------------------------------------------------------------- metrics
class Metrics:
    """In-process counters for /metrics (thread-safe; reset when the server restarts)."""

    def __init__(self, window: int = 10_000):
        self._lock = threading.Lock()
        self.started = time.time()
        self.requests: Counter = Counter()             # "POST /v1/chat/completions 200" -> n
        self.by_tier: Counter = Counter()              # final tier -> n
        self.by_path: Counter = Counter()              # "rag → small_llm" -> n
        self.by_status: Counter = Counter()            # answered / needs_human_review / ...
        self.cost: defaultdict = defaultdict(float)    # tier -> total USD
        self.latencies: deque = deque(maxlen=window)
        self.tier_latencies: defaultdict = defaultdict(lambda: deque(maxlen=window))
        self.escalated = self.reviewed = self.budget_limited = self.timeouts = self.cache_hits = 0
        self.cache_saved_usd = 0.0                     # what the cached answers originally cost
        self.total_cost = 0.0
        self.queries = 0
        self.simulated = False

    def request(self, method: str, path: str, status: int) -> None:
        """Count one HTTP request by endpoint and status code."""
        with self._lock:
            self.requests[f"{method} {path} {status}"] += 1

    def query(self, r: dict) -> None:
        """Record one routed query: its route, cost, latency, escalation, review and budget flags."""
        tier, ms, usd = r["final_tier"], float(r["total_latency_ms"]), float(r["total_cost_usd"])
        with self._lock:
            self.queries += 1
            self.by_tier[tier] += 1
            self.by_path[" → ".join(r.get("path") or []) or "(nothing ran)"] += 1
            self.by_status[r["status"]] += 1
            self.cost[tier] += usd
            self.total_cost += usd
            self.latencies.append(ms)
            self.tier_latencies[tier].append(ms)
            self.escalated += bool(r.get("escalated"))
            self.reviewed += bool(r.get("needs_human_review"))
            self.budget_limited += bool(r.get("budget_limited"))
            if r.get("cache_hit"):
                self.cache_hits += 1
                self.cache_saved_usd += float(r["cache_hit"].get("original_cost_usd") or 0.0)
            self.simulated = self.simulated or bool(r.get("simulated"))

    def timeout(self) -> None:
        """Count one request that timed out (504)."""
        with self._lock:
            self.timeouts += 1

    def snapshot(self) -> dict:
        """Everything /metrics reports, as plain JSON-ready values."""
        with self._lock:
            n = self.queries
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "simulated": self.simulated,
                "requests": dict(self.requests),
                "queries": n,
                "avg_cost_usd": round(self.total_cost / n, 8) if n else None,
                "avg_latency_ms": round(sum(self.latencies) / len(self.latencies), 1) if self.latencies else None,
                "p95_latency_ms": p95(self.latencies),
                "escalation_rate": round(self.escalated / n, 4) if n else None,
                "needs_human_review": self.reviewed,
                "budget_limited": self.budget_limited,
                "semantic_cache": {"hits": self.cache_hits, "hit_rate": round(self.cache_hits / n, 4) if n else None,
                                   "saved_usd": round(self.cache_saved_usd, 8)},
                "timeouts": self.timeouts,
                "by_status": dict(self.by_status),
                "routes": {t: {"queries": c, "avg_cost_usd": round(self.cost[t] / c, 8),
                               "p95_latency_ms": p95(self.tier_latencies[t])}
                           for t, c in self.by_tier.most_common()},
                "paths": dict(self.by_path.most_common()),
                "latency_window": len(self.latencies),
            }


def p95(values: Any) -> Optional[float]:
    """95th percentile (nearest rank) of a sequence, or None when empty."""
    v = sorted(values)
    if not v:
        return None
    return round(v[min(len(v) - 1, max(0, int(-(-0.95 * len(v) // 1)) - 1))], 1)


# ----------------------------------------------------------------- request → query
def question_of(req: ChatCompletionRequest, cfg: Config) -> tuple[str, Optional[bytes]]:
    """The last user message's text, and its image (bytes) if it carries one as a data: URL."""
    users = [m for m in req.messages if m.role == "user"]
    if not users:
        raise ApiError(400, "messages must contain at least one message with role 'user'", param="messages")
    content = users[-1].content
    image = None
    if content is None or isinstance(content, str):
        text = content or ""
    else:
        texts = []
        for part in content:
            if part.type == "text":
                texts.append(part.text or "")
            elif part.image_url is not None:
                if image is not None:
                    raise ApiError(400, "at most one image per question", param="messages")
                image = decode_image(part.image_url.url, cfg.api.max_image_bytes)
        text = "\n".join(t for t in texts if t)
    from validation import validate_query

    if not (text or "").strip():
        raise ApiError(400, "the last user message has no text", param="messages")
    if len(text.strip()) > cfg.api.max_query_chars:
        raise ApiError(400, f"the question is {len(text.strip()):,} characters; the limit is {cfg.api.max_query_chars:,}",
                       param="messages", code="question_too_long")
    text, problem = validate_query(text, cfg.api.max_query_chars)
    if problem:
        raise ApiError(400, problem, param="messages", code="invalid_question")
    return text, image


def decode_image(url: str, limit: int) -> bytes:
    """Bytes of a data:image/...;base64 URL. Remote URLs are refused: the server fetches nothing."""
    if not url.startswith("data:"):
        raise ApiError(400, "image_url must be a data: URL (base64); remote URLs are not fetched", param="messages")
    head, _, data = url.partition(",")
    if ";base64" not in head or not head[5:].startswith("image/"):
        raise ApiError(400, "image_url must be data:image/<type>;base64,<data>", param="messages")
    if len(data) * 3 // 4 > limit:
        raise ApiError(413, f"image exceeds {limit:,} bytes", param="messages", code="image_too_large")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(400, "image_url data is not valid base64", param="messages") from None


def _cleanup(path: Optional[str]) -> None:
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


def completion_body(r: dict, request_model: str) -> dict:
    """OpenAI chat.completion response from a NeuroRoute result, plus the "neuroroute" field."""
    trace = r.get("trace") or []
    p_tok = sum(int(t.get("input_tokens") or 0) for t in trace if t.get("status") == "ok")
    c_tok = sum(int(t.get("output_tokens") or 0) for t in trace if t.get("status") == "ok")
    return {
        "id": f"chatcmpl-{r['query_id']}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "neuroroute",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": r["answer"]},
                     "logprobs": None, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
        "neuroroute": {
            "requested_model": request_model,
            "status": r["status"],
            "path": r.get("path") or [],
            "final_tier": r["final_tier"],
            "models_used": r.get("models_used") or [],
            "confidence": round(float(r["confidence"]), 4),
            "threshold": r["threshold"],
            "met_threshold": r["met_threshold"],
            "risk": round(float(r["risk"]), 4),
            "risk_tier": r["risk_tier"],
            "risk_category": r.get("risk_category"),
            "cost_usd": round(float(r["total_cost_usd"]), 8),
            "latency_ms": round(float(r["total_latency_ms"]), 1),
            "escalated": r["escalated"],
            "escalations": [{"from_tier": d.get("from_tier"), "to_tier": d.get("to_tier"),
                             "trigger": d.get("trigger"), "reason": plain_reason(d, r.get("risk_category") or ""),
                             "detail": d.get("reason")}
                            for d in r.get("escalations") or [] if d.get("escalate")],
            "stop_reason": r.get("stop_reason"),
            "planned_jump": r.get("planned_jump"),
            "needs_human_review": r.get("needs_human_review", False),
            "review_reason": (r.get("review") or {}).get("reason"),
            "budget_limited": r.get("budget_limited", False),
            "budget_notes": r.get("budget_notes") or [],
            "simulated": bool(r.get("simulated")),
            "claims": (r.get("confidence_detail") or {}).get("claims"),
            "cached": None,                   # DEMO_MODE=1 replay: {"reason", "recorded_at"} when it was served
            "cache_hit": ({k: ch.get(k) for k in ("similarity", "cached_query", "cached_at", "original_cost_usd",
                                                  "original_latency_ms", "embedder", "reason")}
                          if (ch := r.get("cache_hit")) else None),
        },
    }


# ----------------------------------------------------------------- the app
def create_app(cfg: Optional[Config] = None, components: Optional[dict] = None) -> FastAPI:
    """Build the API around one shared configuration and set of components (models, retriever, ...)."""
    cfg = cfg or load_config()
    comps = components if components is not None else build_components(cfg)
    metrics = Metrics(cfg.api.metrics_window)
    slots = threading.BoundedSemaphore(cfg.api.max_concurrent)
    pool = ThreadPoolExecutor(max_workers=cfg.api.max_concurrent, thread_name_prefix="nr-api")
    api = FastAPI(title="NeuroRoute", version=VERSION,
                  description="OpenAI-compatible chat completions, routed by NeuroRoute.")
    api.state.cfg, api.state.metrics = cfg, metrics

    @api.middleware("http")
    async def count(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        metrics.request(request.method, request.url.path, response.status_code)
        return response

    @api.exception_handler(ApiError)
    async def api_error(_: Request, e: ApiError) -> JSONResponse:
        return e.response()

    @api.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError) -> JSONResponse:
        first = e.errors()[0] if e.errors() else {}
        where = ".".join(str(x) for x in first.get("loc", []) if x != "body") or None
        return ApiError(400, f"invalid request: {first.get('msg', 'bad input')}" + (f" at {where}" if where else ""),
                        param=where).response()

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": VERSION, "mode": cfg.mode, "simulated": cfg.mode == "mock",
                "models": {"small": cfg.small.model, "medium": cfg.medium.model, "large": cfg.large.model},
                "limits": {"max_body_bytes": cfg.api.max_body_bytes, "timeout_s": cfg.api.timeout_s,
                           "max_concurrent": cfg.api.max_concurrent}}

    @api.get("/metrics")
    def get_metrics() -> dict:
        return metrics.snapshot()

    @api.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> JSONResponse:
        if req.stream:
            raise ApiError(400, "streaming is not supported: send stream=false", param="stream")
        if req.n != 1:
            raise ApiError(400, "only n=1 is supported", param="n")
        if len(req.messages) > cfg.api.max_messages:
            raise ApiError(400, f"{len(req.messages)} messages; the limit is {cfg.api.max_messages}",
                           param="messages", code="too_many_messages")
        text, image = question_of(req, cfg)

        def demo_fallback(reason: str) -> Optional[JSONResponse]:
            """DEMO_MODE=1: a demo question's recorded answer, marked cached, when the network or the API failed."""
            if not cfg.demo.enabled or image is not None:
                return None
            hit = cached_answer(DemoCache(cfg.demo.cache_dir), text, None, cfg.mode, reason)
            if hit is None:
                return None
            body = completion_body(hit["result"], req.model)
            body["neuroroute"]["cached"] = hit["cached"]
            return JSONResponse(body)

        if cfg.demo.enabled and cfg.mode == "live" and image is None and demo_example(text, None):
            reachable, why = network_ok({cfg.spec(r).provider for r in ("small", "medium", "large", "verifier")},
                                        cfg.demo.probe_timeout_s)
            if not reachable and (fb := demo_fallback(why)) is not None:
                return fb
        if not slots.acquire(blocking=False):
            raise ApiError(429, f"server busy: {cfg.api.max_concurrent} requests in flight, retry shortly",
                           type_="rate_limit_error", code="too_many_requests")
        image_path: Optional[str] = None
        started = False
        try:
            if image is not None:
                fd, image_path = tempfile.mkstemp(prefix="nr-api-", suffix=".img")
                with os.fdopen(fd, "wb") as f:
                    f.write(image)
            caps = req.neuroroute.model_dump(exclude_none=True) if req.neuroroute else {}
            # the router plans inside the timeout: it stops escalating in time rather than running into it
            limit_ms = cfg.api.timeout_s * 1000
            caps["max_latency_ms"] = min(caps.get("max_latency_ms", limit_ms), limit_ms)

            def work() -> dict:
                # the slot and the image belong to the work, not the request: after a timeout the thread runs on,
                # and must keep counting against max_concurrent and keep its image until it really ends
                try:
                    return NeuroRoute(cfg, comps).run(text, image_path=image_path, log=cfg.api.log_requests,
                                                      **caps).to_dict()
                finally:
                    _cleanup(image_path)
                    slots.release()

            fut = pool.submit(work)              # the pool has a thread per slot, so the work starts at once
            started = True
            try:
                # shield: on timeout stop waiting, but never cancel the work (it must run its finally)
                result = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(fut)), timeout=cfg.api.timeout_s)
            except asyncio.TimeoutError:
                metrics.timeout()
                if (fb := demo_fallback(f"timed out after {cfg.api.timeout_s:g}s")) is not None:
                    return fb
                raise ApiError(504, f"no answer within {cfg.api.timeout_s:g}s", type_="timeout_error",
                               code="timeout") from None
            except Exception as e:  # noqa: BLE001 - reported to the client in OpenAI's error shape
                if (fb := demo_fallback(f"{type(e).__name__}: {e}")) is not None:
                    return fb
                raise ApiError(500, f"routing failed: {type(e).__name__}: {e}", type_="server_error") from None
        finally:
            if not started:                    # failed before the work began: it can't release its own slot
                _cleanup(image_path)
                slots.release()
        metrics.query(result)
        if result["status"] == "failed" and not str(result.get("answer") or "").strip():   # every model call failed
            if (fb := demo_fallback(result.get("stop_reason") or "provider error")) is not None:
                return fb
            raise ApiError(502, f"no model could answer: {result.get('stop_reason') or 'provider error'}",
                           type_="upstream_error", code="provider_failed")
        return JSONResponse(completion_body(result, req.model))

    return BodyLimit(api, cfg.api.max_body_bytes, metrics.request)  # type: ignore[return-value]


def __getattr__(name: str) -> Any:
    """``api.app`` is built on first use (uvicorn api:app), so importing this module loads no models."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host=os.environ.get("API_HOST", "127.0.0.1"), port=int(os.environ.get("API_PORT", "8000")))
