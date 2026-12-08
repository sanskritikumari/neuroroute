"""Medium LLM: the middle rung of the escalation ladder (small -> RAG + medium -> large).

Default: Groq ``openai/gpt-oss-120b`` (configure via MEDIUM_PROVIDER / MEDIUM_MODEL).
Uses retrieved chunks and calculator results from the context when present.
"""
from __future__ import annotations

from .llm_component import LLMComponent


class MediumLLM(LLMComponent):
    role = "medium"
    name = "medium_llm"
