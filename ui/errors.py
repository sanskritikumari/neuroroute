"""Errors in the dashboard: never a raw traceback on screen. The details go to the error log
(config.UIConfig.error_log, logs/app_errors.log) under a short reference; the user sees one plain sentence, the
reference and a Retry button.

    ref = log_error(cfg.ui.error_log, "Live Router", exc, query="...")
    friendly_failure("ProviderError: timeout after 30s")   # "The model provider didn't answer in time (…)."
"""
from __future__ import annotations

import json
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Optional, Union


def log_error(path: Union[str, Path], where: str, exc: Optional[BaseException] = None, detail: str = "",
              **context: Any) -> str:
    """Append one JSON line (time, reference, where, error, traceback, context) to the error log; return the
    reference shown to the user. Never raises: a failure to log must not become a second error."""
    ref = uuid.uuid4().hex[:8]
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ref": ref, "where": where,
           "error": f"{type(exc).__name__}: {exc}" if exc is not None else detail,
           "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else detail,
           "context": {k: str(v)[:300] for k, v in context.items()}}
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return ref


_KINDS = [
    (re.compile(r"timed? ?out|timeout|deadline", re.I), "The model provider didn't answer in time ({why})."),
    (re.compile(r"\b429\b|rate.?limit", re.I), "The model provider is rate-limiting requests ({why})."),
    (re.compile(r"\b5\d\d\b|unavailable|down|connection|network|refused|resolve", re.I),
     "The model provider couldn't be reached ({why})."),
    (re.compile(r"\b401\b|\b403\b|api.?key|unauthori[sz]ed|forbidden", re.I),
     "The model provider refused the API key. Check GROQ_API_KEY / GEMINI_API_KEY in .env."),
]


def friendly_failure(err: str) -> str:
    """A raw failure reason (an exception string or a provider error) as one plain sentence for the user."""
    why = re.sub(r"^[A-Za-z_.]+(Error|Exception): ", "", str(err or "")).strip()[:120] or "no details"
    for pattern, text in _KINDS:
        if pattern.search(err or ""):
            return text.format(why=why)
    return "Something went wrong while routing this question."


def is_provider_failure(err: str) -> bool:
    """True when the failure is the provider's (timeout, rate limit, outage, key), not a bug in the app."""
    return any(p.search(err or "") for p, _ in _KINDS)
