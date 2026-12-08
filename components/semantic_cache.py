"""Semantic cache: answer a question that was already answered, at cost 0.

Every query is embedded. A new query is answered from the cache when ALL of these hold:

1. cosine similarity to a cached query >= ``semantic_cache.similarity`` (0.95);
2. risk below ``escalation.risk_gate``: the new query's risk by the free heuristic estimate (no model call, so a
   hit really costs nothing), and the cached query's stored risk;
3. the entity guard: the same numbers and the same content words, ignoring case, punctuation, plurals and filler
   words. Embeddings alone score one-token changes in long questions above 0.95: "Helix Atlas Pro 2" vs "Pro 3"
   (0.995), "$33" vs "$35" (0.976). Those are different questions with different answers.

Only answers that are safe to repeat are stored: confident (met the threshold), final (not sent to human review,
not limited by a budget cap), low-risk (below the gate, and never the high-risk tier), text-only. Entries are
stamped with the mode, the embedder and a fingerprint of the models and the knowledge-base documents, so a cached
answer never outlives a model or document change, and they expire after ``ttl_s``. Stored in SQLite; at most
``max_entries`` (least recently used evicted).

Embedders: "minilm" is all-MiniLM-L6-v2 through chromadb (the model RAG uses), "hash" a character 3–5-gram hashing
embedder that needs no download; "auto" takes MiniLM when it loads, else "hash". The two give different similarity
scales, so entries are only compared with entries from the same embedder.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from config import Config

FILLER = {"a", "an", "the", "is", "are", "was", "were", "be", "of", "for", "to", "in", "on", "at", "by", "with",
          "and", "or", "what", "whats", "which", "who", "whom", "whose", "how", "please", "tell", "me", "us", "can",
          "could", "would", "you", "i", "do", "does", "did", "it", "its", "this", "that", "there", "s", "about"}


CONTRACTIONS = {"what's": "what is", "who's": "who is", "where's": "where is", "when's": "when is",
                "how's": "how is", "it's": "it is", "that's": "that is", "there's": "there is", "isn't": "is not",
                "aren't": "are not", "doesn't": "does not", "don't": "do not", "can't": "cannot", "won't": "will not"}


def normalise(text: str) -> str:
    """Lower-case, contractions expanded, punctuation to spaces, single spaces: what gets embedded."""
    t = text.lower().replace("’", "'")
    for k, v in CONTRACTIONS.items():
        t = re.sub(rf"\b{re.escape(k)}\b", v, t)
    t = t.replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^\w$%.]+", " ", t)).strip(" .")


def numbers(text: str) -> tuple:
    """Every number in the text (signs, decimals and thousands separators normalised), sorted."""
    return tuple(sorted(n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)))


def content_words(text: str) -> frozenset:
    """Words that carry the question's meaning: no filler, no numbers, crude plural folding (windows → window)."""
    out = set()
    for w in re.findall(r"[a-z][a-z0-9-]*", text.lower().replace("'", "").replace("’", "")):
        if w in FILLER:
            continue
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return frozenset(out)


def same_entities(a: str, b: str) -> bool:
    """The entity guard: identical numbers and identical content words."""
    return numbers(a) == numbers(b) and content_words(a) == content_words(b)


# ----------------------------------------------------------------- embedders
class HashEmbedder:
    """Character 3–5-gram hashing vectors, L2-normalised: deterministic, no download, no fitting."""
    name = "hash"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._v = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 18,
                                    alternate_sign=False, norm="l2")

    def embed(self, text: str) -> np.ndarray:
        """Dense float32 unit vector for ``text``."""
        return self._v.transform([normalise(text)]).toarray()[0].astype(np.float32)


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 through chromadb's ONNX embedding function (downloads the model on first use)."""
    name = "minilm"

    def __init__(self) -> None:
        from chromadb.utils import embedding_functions

        self._f = embedding_functions.DefaultEmbeddingFunction()
        self.embed("warm up")                      # fail here, not on the first query, if the model can't load

    def embed(self, text: str) -> np.ndarray:
        """Dense float32 unit vector for ``text``."""
        v = np.asarray(self._f([normalise(text)])[0], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)


_EMBEDDERS: dict = {}


def make_embedder(kind: str = "auto") -> Any:
    """The embedder for ``kind`` (cached per process): MiniLM when asked or when "auto" can load it, else hash."""
    kind = (kind or "auto").lower()
    if kind in _EMBEDDERS:
        return _EMBEDDERS[kind]
    emb = None
    if kind in ("auto", "minilm"):
        try:
            emb = MiniLMEmbedder()
        except Exception:  # noqa: BLE001 - not installed, no network for the download, corrupt file...
            if kind == "minilm":
                raise
    emb = emb or HashEmbedder()
    _EMBEDDERS[kind] = emb
    return emb


# ----------------------------------------------------------------- the cache
@dataclass
class CacheHit:
    """A cached answer that may be returned for a new query."""
    answer: str
    similarity: float
    cached_query: str
    confidence: float
    risk: float
    risk_tier: str
    risk_category: str
    final_tier: str
    original_cost_usd: float
    original_latency_ms: float
    cached_at: float
    hits: int
    lookup_ms: float
    embedder: str

    def to_dict(self) -> dict:
        """JSON-ready."""
        return dict(self.__dict__)


def fingerprint(cfg: Config) -> str:
    """Models + knowledge-base documents: a cached answer is only valid while neither changes."""
    parts = [cfg.mode] + [f"{s.provider}/{s.model}" for s in (cfg.small, cfg.medium, cfg.large, cfg.verifier)]
    docs = Path(cfg.rag.docs_dir)
    if docs.exists():
        for p in sorted(docs.rglob("*")):
            if p.is_file():
                st = p.stat()
                parts.append(f"{p.relative_to(docs)}:{st.st_size}:{int(st.st_mtime)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


class SemanticCache:
    """SQLite-backed store with an in-memory matrix of this configuration's entries for the nearest-neighbour search."""

    def __init__(self, cfg: Config, embedder: Any = None, path: Optional[Path] = None):
        self.cfg, self.sc = cfg, cfg.semantic_cache
        self.embedder = embedder or make_embedder(self.sc.embedder)
        self.path = Path(path or self.sc.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scope = f"{cfg.mode}:{self.embedder.name}:{fingerprint(cfg)}"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY, scope TEXT, query TEXT, norm TEXT, vec BLOB, answer TEXT, confidence REAL,
            risk REAL, risk_tier TEXT, risk_category TEXT, final_tier TEXT, cost_usd REAL, latency_ms REAL,
            created REAL, last_hit REAL, hits INTEGER DEFAULT 0, UNIQUE(scope, norm))""")
        self._db.commit()
        self._load()

    # -------------------------------------------------- memory index
    def _load(self) -> None:
        now = time.time()
        with self._lock:
            self._db.execute("DELETE FROM entries WHERE created < ?", (now - self.sc.ttl_s,))
            self._db.commit()
            rows = self._db.execute("SELECT id, vec FROM entries WHERE scope = ?", (self.scope,)).fetchall()
            self._ids = [r[0] for r in rows]
            self._mat = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows
                         else np.zeros((0, 1), dtype=np.float32))

    def __len__(self) -> int:
        return len(self._ids)

    # -------------------------------------------------- lookup
    def lookup(self, query: str, heuristic_risk: float) -> tuple[Optional[CacheHit], str]:
        """(hit or None, why). Free: one embedding and one matrix product, no model call."""
        t0 = time.perf_counter()
        gate = float(self.cfg.escalation.risk_gate)
        if heuristic_risk >= gate:
            return None, f"risk {heuristic_risk:.2f} >= gate {gate:.2f}: never answered from the cache"
        if not self._ids:
            return None, "cache empty"
        v = self.embedder.embed(query)
        with self._lock:
            sims = self._mat @ v
            order = np.argsort(-sims)[:5]               # best few: the top one may fail the entity guard
            cands = [(self._ids[i], float(sims[i])) for i in order if sims[i] >= self.sc.similarity]
        if not cands:
            return None, f"no cached query with similarity >= {self.sc.similarity:.2f} (best {float(sims.max()):.3f})"
        why = ""
        for eid, sim in cands:
            row = self._db.execute("SELECT query, answer, confidence, risk, risk_tier, risk_category, final_tier, "
                                   "cost_usd, latency_ms, created, hits FROM entries WHERE id = ?", (eid,)).fetchone()
            if row is None:
                continue
            q, ans, conf, risk, tier, cat, final, cost, lat, created, hits = row
            if time.time() - created > self.sc.ttl_s:
                why = "expired"
                continue
            if risk >= gate or tier == "high":
                why = "cached query is high-risk"
                continue
            if self.sc.entity_guard and not same_entities(query, q):
                why = f"similar ({sim:.3f}) but different numbers or words: '{q[:60]}'"
                continue
            with self._lock:
                self._db.execute("UPDATE entries SET hits = hits + 1, last_hit = ? WHERE id = ?", (time.time(), eid))
                self._db.commit()
            return CacheHit(ans, round(sim, 4), q, conf, risk, tier, cat, final, cost, lat, created, hits + 1,
                            round((time.perf_counter() - t0) * 1000, 2), self.embedder.name), "hit"
        return None, why or "no usable entry"

    # -------------------------------------------------- store
    def storable(self, result: Any) -> tuple[bool, str]:
        """Whether a finished result may be cached, and why not."""
        gate = float(self.cfg.escalation.risk_gate)
        checks = [(not result.answer, "no answer"), (result.status != "answered", f"status {result.status}"),
                  (not result.met_threshold, "below its confidence threshold"),
                  (result.risk >= gate or result.risk_tier == "high", "high-risk: never cached"),
                  (bool(getattr(result, "needs_human_review", False)), "sent to human review"),
                  (bool(getattr(result, "budget_limited", False)), "limited by a budget cap"),
                  (bool(getattr(result, "cache_hit", None)), "already a cache hit")]
        for bad, why in checks:
            if bad:
                return False, why
        return True, "ok"

    def store(self, query: str, result: Any, has_image: bool = False) -> bool:
        """Cache a finished result if it is safe to repeat (``storable``); text-only questions only."""
        ok, _ = self.storable(result)
        if not ok or has_image:
            return False
        v = self.embedder.embed(query)
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO entries (scope, query, norm, vec, answer, confidence, risk, risk_tier, risk_category, "
                "final_tier, cost_usd, latency_ms, created, last_hit, hits) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0) "
                "ON CONFLICT(scope, norm) DO UPDATE SET answer=excluded.answer, confidence=excluded.confidence, "
                "risk=excluded.risk, risk_tier=excluded.risk_tier, created=excluded.created",
                (self.scope, query, normalise(query), v.astype(np.float32).tobytes(), result.answer,
                 float(result.confidence), float(result.risk), result.risk_tier, result.risk_category,
                 result.final_tier, float(result.total_cost_usd), float(result.total_latency_ms), now, now))
            n = self._db.execute("SELECT COUNT(*) FROM entries WHERE scope = ?", (self.scope,)).fetchone()[0]
            if n > self.sc.max_entries:              # evict the least recently used
                self._db.execute("DELETE FROM entries WHERE id IN (SELECT id FROM entries WHERE scope = ? "
                                 "ORDER BY last_hit ASC LIMIT ?)", (self.scope, n - self.sc.max_entries))
            self._db.commit()
        self._load()
        return True

    def clear(self) -> None:
        """Remove every entry (all scopes)."""
        with self._lock:
            self._db.execute("DELETE FROM entries")
            self._db.commit()
        self._load()


_CACHES: dict = {}
_CACHES_LOCK = threading.Lock()


def semantic_cache_for(cfg: Config) -> Optional[SemanticCache]:
    """The process-wide cache for this configuration (None when disabled or unavailable)."""
    if not cfg.semantic_cache.enabled:
        return None
    key = (str(cfg.semantic_cache.path), cfg.mode, cfg.semantic_cache.embedder, fingerprint(cfg))
    with _CACHES_LOCK:
        if key not in _CACHES:
            try:
                _CACHES[key] = SemanticCache(cfg)
            except Exception:  # noqa: BLE001 - a broken cache must never stop routing
                _CACHES[key] = None
        return _CACHES[key]
