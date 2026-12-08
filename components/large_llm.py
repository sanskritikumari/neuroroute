"""Large LLM: the strong model for hard or escalated queries.

Default: Gemini ``gemini-3.5-flash`` (configure via LARGE_PROVIDER / LARGE_MODEL).
Uses retrieved chunks and calculator results from the context when present.
"""
from __future__ import annotations

from .llm_component import LLMComponent


class LargeLLM(LLMComponent):
    role = "large"
    name = "large_llm"
