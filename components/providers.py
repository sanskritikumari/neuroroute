"""LLM provider calls: Groq and Gemini over HTTPS, plus an offline mock.

Handles, for every component that calls an LLM:
  * timeouts            per model (config.ModelSpec.timeout_s)
  * retries             on 408/409/425/429/5xx and network errors, exponential backoff,
                        honouring Retry-After (config.RetryPolicy)
  * token accounting    from the provider's usage block (thinking tokens count as output)
  * cost                via config.cost_usd
  * log-probabilities   when requested and supported; if the API rejects the
                        logprobs option, the call is retried once without it
  * failover            (config.FailoverConfig) a 429 puts the provider on cool-down and the call moves to the
                        other provider; timeouts / 5xx / network errors fail over after the normal retries
  * outage simulation   ``simulate("groq", "rate_limit" | "down" | "slow")`` to rehearse the fallbacks
"""
from __future__ import annotations

import math
import random
import re
import threading
import time
from dataclasses import replace
from dataclasses import dataclass, field
from typing import Optional, Union

import requests

from config import Config, ModelSpec, RetryPolicy, cost_usd

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class ProviderError(RuntimeError):
    """A provider call failed after all retries."""


class RateLimited(ProviderError):
    """HTTP 429. ``retry_after`` in seconds when the provider said so."""

    def __init__(self, msg: str, retry_after: Optional[float] = None):
        super().__init__(msg)
        self.retry_after = retry_after


# ---- provider health shared by every call in the process: cool-downs after 429s, and simulated outages
_LOCK = threading.Lock()
COOLDOWN: dict[str, float] = {}           # provider -> monotonic time until which it is skipped
SIMULATED: dict[str, str] = {}            # provider -> "rate_limit" | "down" | "slow"
# what this process actually sent to a model (cache hits excluded): the true cost of a run
SPEND: dict[str, float] = {"calls": 0, "usd": 0.0, "cached_calls": 0, "cached_usd": 0.0}


def reset_spend() -> None:
    """Zero the SPEND ledger (the benchmark does this at the start of a run)."""
    with _LOCK:
        SPEND.update(calls=0, usd=0.0, cached_calls=0, cached_usd=0.0)


def spend() -> dict:
    """Calls that reached a model and their cost, plus calls served from the LLM disk cache (cost not paid again)."""
    with _LOCK:
        return dict(SPEND)


def _charge(r: "ProviderResponse", cached: bool) -> None:
    with _LOCK:
        if cached:
            SPEND["cached_calls"] += 1
            SPEND["cached_usd"] += r.cost_usd
        else:
            SPEND["calls"] += 1
            SPEND["usd"] += r.cost_usd
EVENTS: list[dict] = []                   # recent failovers, newest last (for the dashboard / health check)


def simulate(provider: str, mode: Optional[str]) -> None:
    """Rehearse failures: make every call to ``provider`` rate-limited, down, or slow. ``None`` clears it."""
    with _LOCK:
        if mode:
            SIMULATED[provider] = mode
        else:
            SIMULATED.pop(provider, None)


def reset_health() -> None:
    """Clear every cool-down, simulated outage and recorded failover event."""
    with _LOCK:
        COOLDOWN.clear()
        SIMULATED.clear()
        EVENTS.clear()


def cooling_down(provider: str) -> float:
    """Seconds left on the provider's cool-down (0 if none)."""
    with _LOCK:
        return max(0.0, COOLDOWN.get(provider, 0.0) - time.monotonic())


def _note(event: dict) -> None:
    with _LOCK:
        EVENTS.append({**event, "at": time.time()})
        del EVENTS[:-50]


@dataclass
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float          # total wall-clock incl. retries and backoff
    cost_usd: float
    model: str
    attempts: int
    logprobs: Optional[dict] = None
    simulated: bool = False
    raw: dict = field(default_factory=dict, repr=False)
    provider: str = ""
    cached: bool = False             # served from the LLM disk cache (latency_ms / cost_usd are as recorded)
    fallback: Optional[str] = None   # "groq/openai/gpt-oss-20b rate-limited → gemini/…" when a fallback answered


def summarize_logprobs(values: list[float]) -> Optional[dict]:
    """Mean / min log-probability and mean token probability from per-token logprobs (None if there are none)."""
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return None
    avg = sum(vals) / len(vals)
    return {"avg": round(avg, 4), "min": round(min(vals), 4), "n_tokens": len(vals),
            "avg_prob": round(math.exp(avg), 4)}


def retry_after_s(value: Optional[str]) -> Optional[float]:
    """Retry-After as seconds: either a number or an HTTP date."""
    if not value:
        return None
    v = value.strip()
    try:
        return max(0.0, float(v))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
    except (TypeError, ValueError, IndexError):
        return None


def backoff_wait(attempt: int, rp: RetryPolicy, retry_after: Optional[float] = None) -> float:
    """Seconds to wait before retry ``attempt`` (1-based): exponential, capped, 50-100% jitter; Retry-After is a floor."""
    base = min(rp.backoff_max_s, rp.backoff_s * 2 ** (attempt - 1))
    wait = base * (0.5 + 0.5 * random.random()) if rp.jitter else base
    if retry_after is not None:
        wait = max(wait, min(retry_after, rp.retry_after_max_s))
    return wait


def retryable(status: int, rp: RetryPolicy) -> bool:
    """True for HTTP statuses worth retrying: 408/409/425/429 and every 5xx."""
    return status in rp.retry_statuses or 500 <= status <= 599


def post_json(url: str, headers: dict, payload: dict, timeout_s: float, cfg: Config,
              fail_fast_429: bool = False) -> tuple[dict, int]:
    """POST with timeout + retry/backoff. Returns (json, attempts); rate-limit headers, if any, are in
    json["_ratelimit"]. Raises ProviderError, or RateLimited at once on a 429 when ``fail_fast_429`` (a fallback
    is ready, so sleeping through the backoff would only waste demo time)."""
    rp, last = cfg.retry, "unknown error"
    for attempt in range(1, rp.max_retries + 2):
        ra = None
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            if r.status_code < 400:
                data = r.json()
                rl = {k.lower(): v for k, v in r.headers.items() if "ratelimit" in k.lower()}
                if rl and isinstance(data, dict):
                    data["_ratelimit"] = rl
                return data, attempt
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            ra = retry_after_s(r.headers.get("retry-after"))
            if r.status_code == 429 and fail_fast_429:
                raise RateLimited(last, ra)
            if not retryable(r.status_code, rp):
                raise ProviderError(last)              # 400/401/403/404: retrying won't help
        except requests.Timeout:
            last = f"timeout after {timeout_s}s"
        except requests.RequestException as e:
            last = f"network error: {e}"
        if attempt <= rp.max_retries:
            time.sleep(backoff_wait(attempt, rp, ra))
    raise ProviderError(f"failed after {rp.max_retries + 1} attempts: {last}")


class GroqProvider:
    """OpenAI-compatible chat completions on GroqCloud. ``sample_id`` is accepted for interface parity: the API's
    sampling is random, the LLM cache is what makes a given sample replayable."""

    def __init__(self, cfg: Config):
        if not cfg.groq_api_key:
            raise ProviderError("GROQ_API_KEY is not set")
        self.cfg = cfg
        self.fail_fast_429 = False

    def complete(self, spec: ModelSpec, system: str, user: str, json_mode: bool = True,
                 sample_id: Optional[int] = None) -> ProviderResponse:
        """One chat completion on Groq: JSON mode, reasoning effort, logprobs; tokens and cost from the usage block."""
        payload: dict = {"model": spec.model, "temperature": spec.temperature,
                         "max_completion_tokens": spec.max_output_tokens,
                         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if "gpt-oss" in spec.model and self.cfg.groq_reasoning_effort:
            payload["reasoning_effort"] = self.cfg.groq_reasoning_effort
        if spec.request_logprobs:
            payload["logprobs"] = True
        headers = {"Authorization": f"Bearer {self.cfg.groq_api_key}"}
        t0 = time.perf_counter()
        try:
            data, attempts = post_json(GROQ_URL, headers, payload, spec.timeout_s, self.cfg, self.fail_fast_429)
        except RateLimited:
            raise
        except ProviderError as e:
            if spec.request_logprobs and "logprob" in str(e).lower():   # unsupported: retry without
                payload.pop("logprobs", None)
                data, attempts = post_json(GROQ_URL, headers, payload, spec.timeout_s, self.cfg, self.fail_fast_429)
            else:
                raise
        ms = (time.perf_counter() - t0) * 1000
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        lp = None
        content_lp = (choice.get("logprobs") or {}).get("content") or []
        if content_lp:
            lp = summarize_logprobs([t.get("logprob") for t in content_lp])
        u = data.get("usage", {})
        t_in, t_out = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        return ProviderResponse(text, t_in, t_out, ms, cost_usd(spec, t_in, t_out), spec.model, attempts, lp, raw=data)


class GeminiProvider:
    """Gemini generateContent REST API."""

    def __init__(self, cfg: Config):
        if not cfg.gemini_api_key:
            raise ProviderError("GEMINI_API_KEY is not set")
        self.cfg = cfg
        self.fail_fast_429 = False

    def complete(self, spec: ModelSpec, system: str, user: str, json_mode: bool = True,
                 sample_id: Optional[int] = None) -> ProviderResponse:
        """One generateContent call on Gemini: JSON mode, thinking level, logprobs; thinking tokens billed as output."""
        gen: dict = {"temperature": spec.temperature, "maxOutputTokens": spec.max_output_tokens * 4}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if self.cfg.gemini_thinking_level:
            gen["thinkingConfig"] = {"thinkingLevel": self.cfg.gemini_thinking_level}
        if spec.request_logprobs:
            gen["responseLogprobs"] = True
        payload = {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        url, headers = GEMINI_URL.format(model=spec.model), {"x-goog-api-key": self.cfg.gemini_api_key}
        t0 = time.perf_counter()
        try:
            data, attempts = post_json(url, headers, payload, spec.timeout_s, self.cfg, self.fail_fast_429)
        except RateLimited:
            raise
        except ProviderError as e:
            if spec.request_logprobs and "logprob" in str(e).lower():
                gen.pop("responseLogprobs", None)
                data, attempts = post_json(url, headers, payload, spec.timeout_s, self.cfg, self.fail_fast_429)
            else:
                raise
        ms = (time.perf_counter() - t0) * 1000
        cand = (data.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        lp = None
        chosen = (cand.get("logprobsResult") or {}).get("chosenCandidates") or []
        if chosen:
            lp = summarize_logprobs([c.get("logProbability") for c in chosen])
        elif cand.get("avgLogprobs") is not None:
            lp = {"avg": round(float(cand["avgLogprobs"]), 4), "min": None, "n_tokens": None,
                  "avg_prob": round(math.exp(float(cand["avgLogprobs"])), 4)}
        u = data.get("usageMetadata", {})
        t_in = int(u.get("promptTokenCount", 0))
        t_out = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
        return ProviderResponse(text, t_in, t_out, ms, cost_usd(spec, t_in, t_out), spec.model, attempts, lp, raw=data)


class MockProvider:
    """LLM_PROVIDER=mock: simulated models, no network (components/simulator.py, config.MockConfig).

    Tokens = prompt length / 4 in; visible answer + hidden reasoning tokens out (more for bigger models), so cost
    follows the configured prices. Latency = base_ms + ms_per_token x output tokens, +-jitter, all deterministic.
    At temperature > 0 (self-consistency) each sample redraws: questions with a reference cycle through
    n_samples fixed seeds; others vary when the mock is unsure (low confidence). Every response has simulated=True."""

    _counter = 0
    _samples: dict = {}
    _lock = threading.Lock()

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _sample_variation(self, text: str, spec: ModelSpec, user: str) -> str:
        import hashlib
        import json as _json

        from .base import parse_json

        data = parse_json(text)
        if "answer" not in data:
            return text
        MockProvider._counter += 1
        h = int(hashlib.sha256(f"{user}|{MockProvider._counter}".encode()).hexdigest()[:8], 16) / 2**32
        p_change = max(0.0, (0.95 - float(data.get("confidence", 0.5)))) * 1.6 * spec.temperature
        if h < p_change:
            data["answer"] = "I don't know" if h < p_change / 2 else f"{data['answer']} (alternative {int(h * 97)})"
            data["confidence"] = 0.4
        return _json.dumps(data)

    def _next_sample(self, role: str, user: str) -> int:
        """Seeds 0..n_samples-1 in turn per (role, prompt): a self-consistency round always sees the same samples."""
        with MockProvider._lock:
            k = (role, user)
            i = MockProvider._samples.get(k, 0)
            MockProvider._samples[k] = i + 1
        return i % max(1, self.cfg.confidence.n_samples)

    def complete(self, spec: ModelSpec, system: str, user: str, json_mode: bool = True,
                 sample_id: Optional[int] = None) -> ProviderResponse:
        """One simulated call: deterministic reply, tokens, latency and cost from config.MockConfig (simulated=True)."""
        import hashlib

        from .mock_llm import mock_reply

        mc = self.cfg.mock
        sample = None
        if spec.temperature > 0:
            sample = (sample_id % max(1, self.cfg.confidence.n_samples) if sample_id is not None
                      else self._next_sample(spec.role, user))
        text, lp_prob, from_ref = mock_reply(spec.role, system, user, mc, sample)
        if spec.temperature > 0 and not from_ref:
            text = self._sample_variation(text, spec, user)
        if self.cfg.mock_noise > 0:
            text, lp_prob = self._miscalibrate(text, spec, user, lp_prob)
        hv = lambda tag: int(hashlib.sha256(f"{tag}|{spec.role}|{user}|{sample}".encode()).hexdigest()[:8], 16) / 2**32  # noqa: E731
        j = mc.jitter
        t_in = (len(system) + len(user)) // 4
        reasoning = round(mc.reasoning_tokens.get(spec.role, 60) * (1 - j + 2 * j * hv("tok")))
        t_out = max(3, len(text) // 4) + reasoning
        ms = (mc.base_ms.get(spec.role, 400.0) + mc.ms_per_token.get(spec.role, 1.5) * t_out) * (1 - j + 2 * j * hv("ms"))
        return ProviderResponse(text, t_in, t_out, round(ms, 2), cost_usd(spec, t_in, t_out), spec.model, 1,
                                {"avg": round(math.log(lp_prob), 4), "min": round(math.log(max(0.05, lp_prob - 0.35)), 4),
                                 "n_tokens": t_out, "avg_prob": round(lp_prob, 4)}, simulated=True)

    def _miscalibrate(self, text: str, spec: ModelSpec, user: str, lp_prob: float) -> tuple[str, float]:
        """Simulated real-model behaviour (MOCK_CONFIDENCE_NOISE): noisy confidence and logprobs, and an
        occasional confident wrong answer from the small model. Deterministic per prompt."""
        import hashlib
        import json as _json

        from .base import parse_json

        noise = self.cfg.mock_noise
        h = lambda tag: int(hashlib.sha256(f"{tag}|{spec.role}|{user}".encode()).hexdigest()[:8], 16) / 2**32  # noqa: E731
        lp_prob = min(0.995, max(0.3, lp_prob + noise * (2 * h("lp") - 1)))
        data = parse_json(text)
        if "answer" not in data:
            return text, lp_prob
        conf = float(data.get("confidence", 0.5))
        data["confidence"] = round(min(0.99, max(0.01, conf + noise * (2 * h("conf") - 1))), 3)
        if spec.role == "small" and h("wrong") < noise / 2 and not str(data["answer"]).lower().startswith("i don"):
            nums = re.findall(r"\d+", str(data["answer"]))
            data["answer"] = (str(data["answer"]).replace(nums[0], str(int(nums[0]) + 7)) if nums
                              else f"{data['answer']}ville")
            data["confidence"] = round(0.85 + 0.1 * h("c2"), 3)
            lp_prob = 0.9 + 0.08 * h("lp2")
        return _json.dumps(data), lp_prob


def base_provider(spec: ModelSpec, cfg: Config) -> Union[GroqProvider, GeminiProvider, MockProvider]:
    """The raw provider for a spec, without failover (used by the health check to test each key directly)."""
    if cfg.mode == "mock":
        return MockProvider(cfg)
    if spec.provider == "groq":
        return GroqProvider(cfg)
    if spec.provider == "gemini":
        return GeminiProvider(cfg)
    raise ProviderError(f"unknown provider {spec.provider!r}")


def fallback_spec(spec: ModelSpec, cfg: Config) -> Optional[ModelSpec]:
    """The other provider's model for this spec, if failover is on and that provider can be called."""
    fo = cfg.failover
    if not fo.enabled or spec.provider not in fo.fallback:
        return None
    prov, model, usd_in, usd_out = fo.fallback[spec.provider]
    if cfg.mode != "mock" and not (cfg.groq_api_key if prov == "groq" else cfg.gemini_api_key):
        return None
    return replace(spec, provider=prov, model=model, input_usd_per_m=usd_in, output_usd_per_m=usd_out)


class FailoverProvider:
    """Calls the spec's provider; on a rate limit (or, with ``on_errors``, an outage) uses the fallback spec."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _call(self, spec: ModelSpec, system: str, user: str, json_mode: bool, fail_fast: bool,
              sample_id: Optional[int] = None) -> ProviderResponse:
        sim = SIMULATED.get(spec.provider)
        if sim == "rate_limit":
            raise RateLimited(f"HTTP 429 (simulated rate limit on {spec.provider})", 30.0)
        if sim == "down":
            raise ProviderError(f"network error (simulated outage of {spec.provider})")
        if sim == "slow":
            time.sleep(min(spec.timeout_s, 120.0))
            raise ProviderError(f"timeout after {spec.timeout_s}s (simulated slow {spec.provider})")
        p = base_provider(spec, self.cfg)
        p.fail_fast_429 = fail_fast
        # sample_id only when set: providers (and test fakes) with the older 4-argument signature keep working
        r = (p.complete(spec, system, user, json_mode) if sample_id is None
             else p.complete(spec, system, user, json_mode, sample_id=sample_id))
        r.provider = spec.provider
        return r

    def complete(self, spec: ModelSpec, system: str, user: str, json_mode: bool = True,
                 sample_id: Optional[int] = None) -> ProviderResponse:
        """One LLM call: disk cache (components/llm_cache.py) → provider → failover. A cache hit returns the reply
        with its recorded latency and cost. Temperature > 0 is only cached with a sample_id."""
        from .llm_cache import cache_for

        cache, key = cache_for(self.cfg), None
        if cache is not None and not SIMULATED.get(spec.provider) and (spec.temperature == 0 or sample_id is not None):
            key = cache.key(self.cfg, spec, system, user, json_mode, sample_id)
            hit = cache.get(key)
            if hit is not None:
                r = ProviderResponse(hit["text"], hit["input_tokens"], hit["output_tokens"], hit["latency_ms"],
                                     hit["cost_usd"], hit["model"], hit["attempts"], hit.get("logprobs"),
                                     simulated=hit.get("simulated", False), provider=hit.get("provider", spec.provider),
                                     cached=True)
                _charge(r, cached=True)
                return r
        r = self._complete(spec, system, user, json_mode, sample_id)
        _charge(r, cached=False)
        if key is not None and r.fallback is None and r.text:
            cache.put(key, r.model, {"text": r.text, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                                     "latency_ms": r.latency_ms, "cost_usd": r.cost_usd, "model": r.model,
                                     "attempts": r.attempts, "logprobs": r.logprobs, "simulated": r.simulated,
                                     "provider": r.provider})
        return r

    def _complete(self, spec: ModelSpec, system: str, user: str, json_mode: bool,
                  sample_id: Optional[int]) -> ProviderResponse:
        fb = fallback_spec(spec, self.cfg)
        wait = cooling_down(spec.provider)
        why = None
        if fb is not None and wait > 0:
            why = f"{spec.provider} cooling down after a rate limit ({wait:.0f}s left)"
        else:
            try:
                return self._call(spec, system, user, json_mode, fail_fast=fb is not None, sample_id=sample_id)
            except RateLimited as e:
                cool = max(self.cfg.failover.cooldown_s, e.retry_after or 0.0)
                with _LOCK:
                    COOLDOWN[spec.provider] = time.monotonic() + cool
                if fb is None:
                    raise
                why = f"{spec.provider} rate-limited (cool-down {cool:.0f}s)"
            except ProviderError as e:
                if fb is None or not self.cfg.failover.on_errors or "is not set" in str(e) \
                        or re.search(r"HTTP (400|401|403|404)\b", str(e)):
                    raise                                   # config errors: a fallback would hide them
                why = f"{spec.provider} failed: {str(e)[:120]}"
        r = self._call(fb, system, user, json_mode, fail_fast=False, sample_id=sample_id)
        r.fallback = f"{spec.provider}/{spec.model} → {fb.provider}/{fb.model}: {why}"
        _note({"from": f"{spec.provider}/{spec.model}", "to": f"{fb.provider}/{fb.model}", "reason": why})
        return r


def get_provider(spec: ModelSpec, cfg: Config) -> FailoverProvider:
    """Provider for a spec, with failover and outage simulation (config.FailoverConfig)."""
    return FailoverProvider(cfg)
