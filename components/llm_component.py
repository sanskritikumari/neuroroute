"""Answering-LLM component shared by small_llm and large_llm.

Builds the prompt from the query and context (retrieved chunks, calculator
results), calls the configured provider and returns the shared ComponentResult.
The model's self-reported confidence goes in ``metadata["self_confidence"]``
for the confidence check.
"""
from __future__ import annotations

import time
from typing import Optional

from config import CONFIG, Config

from .base import ComponentResult, Context, make_result, parse_json, render_context, with_timeout
from .prompts import ANSWER_SYSTEM, answer_user
from .providers import ProviderError, get_provider


class LLMComponent:
    role = "small"
    name = "llm"

    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or CONFIG
        self.spec = self.cfg.spec(self.role)

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Answer the query with this role's model, using the context (chunks, calculator result) when given."""
        t0 = time.perf_counter()
        ctx_text = render_context(context)
        try:
            spec = with_timeout(self.spec, context)
            r = get_provider(spec, self.cfg).complete(spec, ANSWER_SYSTEM, answer_user(query, ctx_text),
                                                      sample_id=(context or {}).get("sample_id"))
        except (ProviderError, KeyError, ValueError) as e:
            return make_result(self.name, latency_ms=(time.perf_counter() - t0) * 1000, model=self.spec.model,
                               provider=self.spec.provider, error=str(e))
        data = parse_json(r.text)
        answer = str(data.get("answer", r.text)).strip()
        try:
            self_conf = min(1.0, max(0.0, float(data.get("confidence", 0.5))))
        except (TypeError, ValueError):
            self_conf = 0.5
        return make_result(
            self.name, answer, r.latency_ms, r.input_tokens, r.output_tokens, r.cost_usd, r.logprobs,
            model=r.model, provider=r.provider or self.spec.provider, fallback=r.fallback,
            self_confidence=self_conf, attempts=r.attempts,
            used_context=bool(ctx_text), parsed_json=bool(data), simulated=r.simulated, cached=r.cached,
            raw_text=r.text[:500])
