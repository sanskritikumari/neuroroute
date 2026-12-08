"""RAG component: ChromaDB retrieval over the documents in data/docs.

``run(query, context)`` returns the top-k chunks and a retrieval similarity
score. It does not answer by itself (``answer`` is ""): the answering LLM
(small_llm / large_llm) receives the chunks via ``context["chunks"]``.

* Ingestion: every .md / .txt file in data/docs is split into ~800-character
  chunks on paragraph boundaries, with overlap, and upserted into a persistent
  Chroma collection (cosine space; Chroma's default local MiniLM embeddings,
  downloaded once and free to run).
* Similarity: 1 - cosine distance, clipped to 0..1. ``metadata`` reports the
  top and mean similarity, and whether the top hit clears the configured minimum.
* Multi-hop (``context["multi_hop"]=True``): entities named in the top chunk
  (capitalised phrases not in the query) are searched as a second hop, for
  questions like "who leads the team that owns X?".
* If chromadb isn't installed, a TF-IDF index with the same interface is used,
  and ``metadata["backend"]`` says so.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Optional

from config import CONFIG, Config

from .base import Chunk, ComponentResult, Context, make_result

log = logging.getLogger(__name__)


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and not p.strip().startswith("#")]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p if overlap else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
        while len(cur) > size * 1.5:          # very long paragraph: hard split
            chunks.append(cur[:size])
            cur = cur[size - overlap:]
    if cur:
        chunks.append(cur)
    return chunks


def load_docs(docs_dir: Path, size: int, overlap: int) -> list[tuple[str, str, str]]:
    """(chunk_id, text, source) for every chunk of every doc."""
    out = []
    for p in sorted(Path(docs_dir).glob("*")):
        if p.suffix.lower() not in (".md", ".txt"):
            continue
        for i, c in enumerate(chunk_text(p.read_text(encoding="utf-8"), size, overlap)):
            cid = hashlib.md5(f"{p.name}:{i}:{c}".encode()).hexdigest()[:16]
            out.append((cid, c, p.name))
    return out


class _ChromaIndex:
    backend = "chromadb"

    def __init__(self, cfg: Config):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(cfg.rag.chroma_dir))
        self.col = self.client.get_or_create_collection(cfg.rag.collection, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.col.count()

    def add(self, rows: list[tuple[str, str, str]]) -> None:
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]
            self.col.upsert(ids=[r[0] for r in b], documents=[r[1] for r in b], metadatas=[{"source": r[2]} for r in b])

    def search(self, query: str, k: int) -> list[Chunk]:
        r = self.col.query(query_texts=[query], n_results=k)
        return [Chunk(id=i, text=t, source=(m or {}).get("source", ""), similarity=round(max(0.0, min(1.0, 1 - d)), 4))
                for i, t, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


class _TfidfIndex:
    backend = "tfidf-fallback"

    def __init__(self, cfg: Config):
        self.rows: list[tuple[str, str, str]] = []
        self.vec = self.mat = None

    def count(self) -> int:
        return len(self.rows)

    def add(self, rows: list[tuple[str, str, str]]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        known = {r[0] for r in self.rows}
        self.rows += [r for r in rows if r[0] not in known]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform([r[1] for r in self.rows])

    def search(self, query: str, k: int) -> list[Chunk]:
        if self.mat is None:
            return []
        import numpy as np

        s = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
        return [Chunk(id=self.rows[i][0], text=self.rows[i][1], source=self.rows[i][2], similarity=round(float(s[i]), 4))
                for i in np.argsort(-s, kind="stable")[:k] if s[i] > 0]


RAG_VERSION = 2   # bump when retrieval behaviour changes: invalidates cached benchmark results


def resolved_backend(cfg: Config) -> str:
    """The index RAG will use under this config: "chroma" or "tfidf" (RAG_BACKEND=auto picks chroma if installed)."""
    want = str(cfg.rag.backend).lower()
    if want in ("tfidf", "chroma"):
        return want
    import importlib.util

    return "chroma" if importlib.util.find_spec("chromadb") is not None else "tfidf"


class RAG:
    name = "rag"

    def __init__(self, cfg: Optional[Config] = None, prefer_chroma: bool = True):
        self.cfg = cfg or CONFIG
        if str(self.cfg.rag.backend).lower() == "chroma":           # explicit: no silent fallback
            self.index = _ChromaIndex(self.cfg)
            if self.index.count() == 0:
                self.ingest()
            return
        try:
            if not prefer_chroma or str(self.cfg.rag.backend).lower() == "tfidf":
                raise ImportError
            self.index = _ChromaIndex(self.cfg)
            if self.index.count() == 0:
                self.ingest()          # inside the try: Chroma downloads its embedding model on first use
        except ImportError:
            if prefer_chroma and str(self.cfg.rag.backend).lower() != "tfidf":
                log.warning("chromadb not installed; using the TF-IDF fallback index")
            self.index = _TfidfIndex(self.cfg)
        except Exception as e:  # noqa: BLE001 - e.g. old sqlite3, or the embedding model can't be downloaded
            log.warning("chromadb unavailable (%s: %s); using the TF-IDF fallback index", type(e).__name__, e)
            self.index = _TfidfIndex(self.cfg)
        if self.index.count() == 0:
            self.ingest()

    def ingest(self, docs_dir: Optional[Path] = None) -> int:
        """Chunk every .md / .txt file in the docs folder and add it to the index; returns the number of chunks."""
        rows = load_docs(docs_dir or self.cfg.rag.docs_dir, self.cfg.rag.chunk_chars, self.cfg.rag.chunk_overlap)
        if rows:
            self.index.add(rows)
        return len(rows)

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Top-k chunks for the query with similarity scores; with multi_hop, also follow the top chunk's bridging entities."""
        context = context or {}
        k = int(context.get("top_k") or self.cfg.rag.top_k)
        t0 = time.perf_counter()
        try:
            chunks = self.index.search(query, k)
            hops = 1
            if context.get("multi_hop") and chunks:
                hops = 2
                seen, ql = {c["id"] for c in chunks}, query.lower()
                ents = re.findall(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", chunks[0]["text"])
                bridge = []
                for e in [e for e in dict.fromkeys(ents) if e.lower() not in ql][:4]:
                    for c in self.index.search(e, 1):
                        # a hop must clear the same relevance floor as any retrieval: generic names ("Helix
                        # Systems", on every page) fall below it, real bridging entities ("Team Halcyon") don't
                        if c["id"] not in seen and c["similarity"] >= self.cfg.thresholds.rag_min_similarity:
                            seen.add(c["id"])
                            bridge.append(c)
                # the bridge evidence follows the top chunk it came from, ahead of weaker first-hop siblings
                chunks = chunks[:1] + bridge + chunks[1:]
        except Exception as e:  # noqa: BLE001 - retrieval failure must not crash the router
            return make_result(self.name, latency_ms=(time.perf_counter() - t0) * 1000, chunks=[],
                               backend=self.index.backend, error=f"{type(e).__name__}: {e}")
        sims = [c["similarity"] for c in chunks]
        top = max(sims) if sims else 0.0
        return make_result(
            self.name, "", (time.perf_counter() - t0) * 1000, chunks=chunks, top_similarity=top,
            mean_similarity=round(sum(sims) / len(sims), 4) if sims else 0.0,
            relevant=top >= self.cfg.thresholds.rag_min_similarity, hops=hops, k=k, backend=self.index.backend)
