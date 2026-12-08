"""Small LLM: the fast, cheap first responder.

Default: Groq ``openai/gpt-oss-20b`` (configure via SMALL_PROVIDER / SMALL_MODEL).
Uses retrieved chunks and calculator results from the context when present.
"""
from __future__ import annotations

from .llm_component import LLMComponent


class SmallLLM(LLMComponent):
    role = "small"
    name = "small_llm"
