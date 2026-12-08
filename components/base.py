"""Shared component interface.

Every component exposes::

    run(query: str, context: Context) -> ComponentResult

where ``ComponentResult`` is a plain dict with exactly these keys::

    answer          str            the component's answer ("" for pure retrieval)
    latency_ms      float          wall-clock time of the component call
    input_tokens    int            LLM tokens in (0 for non-LLM components)
    output_tokens   int            LLM tokens out, incl. reasoning / thinking tokens
    cost_usd        float          from config prices
    logprobs        dict | None    {"avg", "min", "n_tokens"} when the provider returns them
    metadata        dict           component-specific details (always has "component";
                                   has "error" when the call failed)

``Context`` carries what earlier steps produced (retrieved chunks, a calculator
result, an answer to verify), so components can be chained by the executor.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Optional, Protocol, TypedDict

if TYPE_CHECKING:
    from config import ModelSpec


class Chunk(TypedDict):
    id: str
    text: str
    source: str
    similarity: float


class Context(TypedDict, total=False):
    chunks: list[Chunk]                 # from rag
    calculation: dict                   # from calculator: {"expression", "value"}
    answer: str                         # for verifier: the answer to check
    multi_hop: bool                     # rag: do a second retrieval hop
    top_k: int                          # rag: override config top_k
    other_answers: list                 # answers from other models (shown to the verifier)
    timeout_s: float                    # executor deadline: caps the provider timeout for this call
    temperature: float                  # sampling temperature override (self-consistency samples)
    sample_id: int                      # which self-consistency sample (0..n-1): part of the LLM cache key


class ComponentResult(TypedDict):
    answer: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    logprobs: Optional[dict]
    metadata: dict


class Component(Protocol):
    name: str

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Answer (or retrieve / compute / verify) for ``query``, given ``context`` from earlier nodes."""
        ...


def make_result(component: str, answer: str = "", latency_ms: float = 0.0, input_tokens: int = 0,
                output_tokens: int = 0, cost_usd: float = 0.0, logprobs: Optional[dict] = None,
                **metadata: Any) -> ComponentResult:
    """Build a ComponentResult with the exact shared schema."""
    return ComponentResult(answer=answer, latency_ms=round(float(latency_ms), 2), input_tokens=int(input_tokens),
                           output_tokens=int(output_tokens), cost_usd=float(cost_usd), logprobs=logprobs,
                           metadata={"component": component, **metadata})


def render_context(context: Optional[Context]) -> str:
    """Turn context into the text block LLMs see."""
    if not context:
        return ""
    parts = []
    for c in context.get("chunks") or []:
        parts.append(f"[source: {c['source']} | similarity {c['similarity']:.2f}]\n{c['text']}")
    calc = context.get("calculation")
    if calc and calc.get("value") is not None:
        parts.append(f"[calculator] {calc.get('expression')} = {calc['value']}")
    for a in context.get("other_answers") or []:
        parts.append(f"[another model answered] {a}")
    return "\n\n".join(parts)


def with_timeout(spec: ModelSpec, context: Optional[Context]) -> ModelSpec:
    """Apply per-call overrides from the context: the executor's remaining deadline
    (caps the timeout) and a sampling temperature (self-consistency)."""
    from dataclasses import replace

    ctx = context or {}
    if ctx.get("timeout_s") is not None:
        spec = replace(spec, timeout_s=max(1.0, min(spec.timeout_s, float(ctx["timeout_s"]))))
    if ctx.get("temperature") is not None:
        spec = replace(spec, temperature=float(ctx["temperature"]))
    return spec


def parse_json(text: str) -> dict:
    """First JSON object in a model reply (tolerates code fences and preamble)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}
