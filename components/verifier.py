"""Verifier component: an independent LLM judges a proposed answer.

    Verifier().verify(query, answer, context=None) -> {verdict, score, reason, ...}
    Verifier().run(query, {"answer": ..., "chunks": ...})   # shared interface

Returns the shared ComponentResult plus top-level ``verdict``
("correct" | "incorrect" | "uncertain"), ``score`` (0-1 probability that the
answer is correct) and ``reason``. ``answer`` holds the verdict, and
``metadata["passed"]`` is ``score >= config.thresholds.verifier_pass``.

Default model: Groq ``openai/gpt-oss-120b``, a different family from the large
model so the check is more independent (configure via VERIFIER_PROVIDER / VERIFIER_MODEL).
"""
from __future__ import annotations

import time
from typing import Optional

from config import CONFIG, Config

from .base import ComponentResult, Context, make_result, parse_json, render_context, with_timeout
from .prompts import VERIFY_SYSTEM, verify_user
from .providers import ProviderError, get_provider

VERDICTS = ("correct", "incorrect", "uncertain")


class Verifier:
    name = "verifier"

    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or CONFIG
        self.spec = self.cfg.verifier

    def verify(self, query: str, answer: str, context: Optional[Context] = None) -> dict:
        """Judge a proposed answer: {verdict, score 0-1, reason}."""
        ctx = dict(context or {})
        ctx["answer"] = answer
        return self.run(query, ctx)  # type: ignore[arg-type]

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Component interface: verify ``context['answer']`` for the query, with the context as evidence."""
        context = context or {}
        answer = str(context.get("answer", "")).strip()
        t0 = time.perf_counter()
        if not answer:
            res = make_result(self.name, "uncertain", 0.0, error="no answer to verify", passed=False)
            return {**res, "verdict": "uncertain", "score": 0.0, "reason": "no answer to verify"}  # type: ignore[return-value]
        try:
            spec = with_timeout(self.spec, context)
            r = get_provider(spec, self.cfg).complete(spec, VERIFY_SYSTEM, verify_user(query, answer, render_context(context)))
        except ProviderError as e:
            res = make_result(self.name, "uncertain", (time.perf_counter() - t0) * 1000, model=self.spec.model,
                              error=str(e), passed=False)
            return {**res, "verdict": "uncertain", "score": 0.0, "reason": f"verifier unavailable: {e}"}  # type: ignore[return-value]
        data = parse_json(r.text)
        verdict = str(data.get("verdict", "uncertain")).lower().strip()
        verdict = verdict if verdict in VERDICTS else "uncertain"
        try:
            score = min(1.0, max(0.0, float(data.get("score", 0.5))))
        except (TypeError, ValueError):
            score = 0.5
        reason = str(data.get("reason", "")).strip()[:300]
        res = make_result(self.name, verdict, r.latency_ms, r.input_tokens, r.output_tokens, r.cost_usd, r.logprobs,
                          model=r.model, provider=r.provider or self.spec.provider, fallback=r.fallback, verdict=verdict, score=score, reason=reason,
                          passed=score >= self.cfg.thresholds.verifier_pass, verified_answer=answer,
                          attempts=r.attempts, simulated=r.simulated, cached=r.cached)
        return {**res, "verdict": verdict, "score": score, "reason": reason}  # type: ignore[return-value]
