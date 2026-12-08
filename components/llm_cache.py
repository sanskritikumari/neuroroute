"""Disk cache for every LLM call (config.LLMCacheConfig), in one SQLite file.

Key: (mode, provider, model, system prompt, user prompt, temperature, sample_id, and every request option that can
change the reply: JSON mode, max tokens, logprobs, reasoning effort / thinking level, and the simulator's parameters
in mock mode). A cached call returns the reply exactly as recorded, including its original latency_ms and cost_usd,
so benchmark reruns report the same numbers; the response is flagged ``cached=True``.

Rules (components/providers.FailoverProvider applies them):
  * temperature 0 calls are cached with sample_id 0; temperature > 0 calls only with an explicit sample_id
    (self-consistency passes 0..n-1), otherwise every sample would come back identical
  * only clean replies from the requested model are stored: no errors, no failover answers
  * simulated outages ("Rehearse a failure") bypass the cache, so rehearsals still fail
  * the health check calls providers directly and never uses the cache
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from config import Config, ModelSpec

_INSTANCES: dict[str, "LLMCache"] = {}
_INSTANCES_LOCK = threading.Lock()


class LLMCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, created REAL, model TEXT, "
                         "response TEXT)")
        self._db.commit()
        self.hits = self.misses = self.writes = 0

    @staticmethod
    def key(cfg: Config, spec: ModelSpec, system: str, user: str, json_mode: bool, sample_id: Optional[int]) -> str:
        """Cache key for one call: mode, provider, model, prompts, temperature, sample_id and every reply-changing option."""
        extra: dict = {}
        if spec.provider == "groq":
            extra["reasoning_effort"] = cfg.groq_reasoning_effort if "gpt-oss" in spec.model else None
        if spec.provider == "gemini":
            extra["thinking_level"] = cfg.gemini_thinking_level
        if cfg.mode == "mock":
            from .simulator import fingerprint

            extra["sim"] = fingerprint(cfg)
        parts = [cfg.mode, spec.provider, spec.model, system, user, float(spec.temperature), int(sample_id or 0),
                 bool(json_mode), spec.max_output_tokens, bool(spec.request_logprobs), extra]
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> Optional[dict]:
        """The recorded reply for ``key``, or None (counts hits and misses)."""
        with self._lock:
            row = self._db.execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, model: str, record: dict) -> None:
        """Store a reply (text, tokens, latency, cost, logprobs) under ``key``."""
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?)",
                             (key, time.time(), model, json.dumps(record, default=str)))
            self._db.commit()
            self.writes += 1

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    def clear(self) -> None:
        """Delete every cached call."""
        with self._lock:
            self._db.execute("DELETE FROM calls")
            self._db.commit()

    def stats(self) -> dict:
        """Path, number of entries, and this process's hits, misses and writes."""
        return {"path": str(self.path), "entries": len(self), "hits": self.hits, "misses": self.misses,
                "writes": self.writes}


def cache_for(cfg: Config) -> Optional[LLMCache]:
    """The process-wide cache for this config's path, or None when disabled."""
    lc = cfg.llm_cache
    if not lc.enabled:
        return None
    p = str(Path(lc.path).resolve())
    with _INSTANCES_LOCK:
        if p not in _INSTANCES:
            _INSTANCES[p] = LLMCache(Path(p))
        return _INSTANCES[p]
