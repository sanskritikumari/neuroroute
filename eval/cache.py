"""Disk cache for benchmark results, so reruns are free.

One small JSON file per entry under results/cache/<namespace>/<sha256>.json. The key is
built from everything that can change the result (system name, its config fingerprint, the
query, the mode), so changing a model ID or a threshold automatically misses the cache,
and re-running an identical setup never calls an API.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path
from typing import Any, Optional


def make_key(*parts: Any) -> str:
    """Stable SHA-256 key of any JSON-serialisable parts."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class ResultCache:
    def __init__(self, root: Path, enabled: bool = True):
        self.root, self.enabled = Path(root), enabled
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    def _path(self, namespace: str, key: str) -> Path:
        return self.root / namespace / f"{key}.json"

    def get(self, namespace: str, key: str) -> Optional[dict]:
        """The cached value for (namespace, key), or None."""
        if not self.enabled:
            return None
        p = self._path(namespace, key)
        if p.exists():
            try:
                val = json.loads(p.read_text(encoding="utf-8"))
                with self._lock:
                    self.hits += 1
                return val
            except (OSError, ValueError):
                pass
        with self._lock:
            self.misses += 1
        return None

    def put(self, namespace: str, key: str, value: dict) -> None:
        """Store a value atomically for (namespace, key)."""
        if not self.enabled:
            return
        p = self._path(namespace, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        # unique temp name per write: concurrent workers may store the same key at the same moment
        tmp = p.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(value, default=str), encoding="utf-8")
        tmp.replace(p)                      # atomic: no half-written entries on interrupt
