"""vision: OCR for an attached image (receipt, label, scanned page, screenshot).

Runs the local Tesseract binary (no API, no cost) on ``context["image_path"]`` and returns the text both as the
answer and as one evidence chunk, so downstream models read it like a retrieved document and the confidence
scorer can check grounding against it.

Enabled when ``tesseract`` is on PATH (config.graph.vision_available); install with
``apt install tesseract-ocr`` / ``brew install tesseract``.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from config import CONFIG, Config

from .base import ComponentResult, Context, make_result

MAX_CHARS = 4000            # keep prompts small: receipts and labels fit easily


def tesseract_available() -> bool:
    """True when the tesseract binary is on PATH."""
    return shutil.which("tesseract") is not None


class OCR:
    name = "vision"

    def __init__(self, cfg: Optional[Config] = None, timeout_s: float = 30.0):
        self.cfg = cfg or CONFIG
        self.timeout_s = timeout_s

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Read the text of ``context['image_path']`` with Tesseract; returns it as the answer and as one evidence chunk."""
        t0 = time.perf_counter()
        path = (context or {}).get("image_path")
        ms = lambda: (time.perf_counter() - t0) * 1000  # noqa: E731
        if not path or not Path(path).exists():
            return make_result(self.name, latency_ms=ms(), error="no image attached")
        if not tesseract_available():
            return make_result(self.name, latency_ms=ms(), error="tesseract is not installed")
        try:
            out = subprocess.run(["tesseract", str(path), "-", "--psm", "3"], capture_output=True, text=True,
                                 timeout=min(self.timeout_s, float((context or {}).get("timeout_s") or self.timeout_s)))
        except subprocess.TimeoutExpired:
            return make_result(self.name, latency_ms=ms(), error="OCR timed out")
        text = " ".join(out.stdout.split())[:MAX_CHARS]
        if out.returncode != 0 or not text:
            return make_result(self.name, latency_ms=ms(),
                               error=(out.stderr.strip().splitlines() or ["no text found in the image"])[-1])
        chunk = {"source": f"image: {Path(path).name} (OCR)", "similarity": 1.0, "text": text}
        return make_result(self.name, answer=text, latency_ms=ms(), chunks=[chunk], chars=len(text), engine="tesseract")
