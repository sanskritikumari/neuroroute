"""NeuroRoute components. All share ``run(query, context) -> ComponentResult``."""
from __future__ import annotations

from typing import Optional

from config import Config

from .base import Chunk, ComponentResult, Context, make_result
from .calculator import Calculator
from .large_llm import LargeLLM
from .medium_llm import MediumLLM
from .rag import RAG
from .small_llm import SmallLLM
from .verifier import Verifier
from .ocr import OCR

__all__ = ["Chunk", "ComponentResult", "Context", "make_result", "SmallLLM", "MediumLLM", "LargeLLM", "RAG", "Calculator",
           "Verifier", "build_components"]


def build_components(cfg: Optional[Config] = None, prefer_chroma: bool = True) -> dict:
    """One instance of each component, keyed by name."""
    return {"small_llm": SmallLLM(cfg), "medium_llm": MediumLLM(cfg), "large_llm": LargeLLM(cfg), "rag": RAG(cfg, prefer_chroma=prefer_chroma),
            "calculator": Calculator(cfg), "verifier": Verifier(cfg), "vision": OCR(cfg)}
