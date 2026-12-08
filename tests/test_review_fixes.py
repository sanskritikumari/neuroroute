"""Code-review fixes: Chroma failures fall back to TF-IDF, the Chroma index maps results correctly,
the embedder survives a broken embedding model, and app.wide() works on older Streamlit versions."""
from __future__ import annotations

import sys
import types

import pytest

from config import load_config


def fake_chromadb(fail_on: str = "") -> types.ModuleType:
    """Minimal stand-in for chromadb's client API (PersistentClient → collection: count/upsert/query)."""
    store: dict = {}

    class Col:
        def count(self):
            return len(store)

        def upsert(self, ids, documents, metadatas):
            if fail_on == "upsert":
                raise RuntimeError("could not download the embedding model")
            store.update({i: (d, m) for i, d, m in zip(ids, documents, metadatas)})

        def query(self, query_texts, n_results):
            q = set(query_texts[0].lower().split())
            ranked = sorted(store.items(), key=lambda kv: -len(q & set(kv[1][0].lower().split())))[:n_results]
            return {"ids": [[k for k, _ in ranked]], "documents": [[v[0] for _, v in ranked]],
                    "metadatas": [[v[1] for _, v in ranked]], "distances": [[0.25 for _ in ranked]]}

    class Client:
        def __init__(self, path):
            if fail_on == "init":
                raise RuntimeError("Your system has an unsupported version of sqlite3")

        def get_or_create_collection(self, name, metadata=None):
            return Col()

    return types.SimpleNamespace(PersistentClient=Client)


@pytest.mark.parametrize("fail_on", ["init", "upsert"])
def test_chroma_failures_fall_back_to_tfidf(monkeypatch, fail_on):
    from components.rag import RAG

    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb(fail_on))
    rag = RAG(load_config("mock"))
    assert rag.index.backend == "tfidf-fallback" and rag.index.count() > 0
    r = rag.run("What is the refund window for Helix Atlas Pro?", {})
    assert r["metadata"]["chunks"] and not r["metadata"].get("error")


def test_chroma_index_maps_results(monkeypatch):
    from components.rag import RAG

    from dataclasses import replace

    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb())
    cfg = load_config("mock")
    cfg.rag = replace(cfg.rag, backend="auto")      # RAG_BACKEND=tfidf (the Docker image) would skip chromadb
    rag = RAG(cfg)
    assert rag.index.backend == "chromadb" and rag.index.count() > 0
    r = rag.run("What is the refund window for Helix Atlas Pro?", {"multi_hop": True})
    c = r["metadata"]["chunks"][0]
    assert set(c) == {"id", "text", "source", "similarity"} and c["similarity"] == 0.75
    assert c["source"].endswith(".md") and r["metadata"]["backend"] == "chromadb" and not r["metadata"].get("error")


def test_embedder_survives_broken_model():
    from confidence import Embedder

    e = Embedder("tfidf")
    e.fn, e.backend = (lambda texts: (_ for _ in ()).throw(RuntimeError("offline"))), "chroma-minilm"
    sims = e.similarities("the dose is 150 mg daily", ["150 mg per day is the dose", "Paris"])
    assert e.backend == "tfidf" and sims[0] > sims[1]


def test_wide_falls_back_on_non_typeerror(monkeypatch):
    import runpy

    from config import ROOT
    from tests import st_stub as st

    st.reset()
    monkeypatch.setitem(sys.modules, "streamlit", st.module())
    ns = runpy.run_path(str(ROOT / "app.py"), run_name="not_main")      # defines wide()
    calls = []

    def old_image(path, width=None, use_container_width=False):
        if isinstance(width, str):
            raise ValueError("width must be an integer")                    # what old Streamlit versions do
        calls.append(use_container_width)

    ns["wide"](old_image, "x.png")
    assert calls == [True]
