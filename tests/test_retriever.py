"""Retriever quality on the private-docs questions of eval/dataset.json (TF-IDF index, deterministic).

Requirement: the gold answer appears in the top-3 retrieved chunks for at least 95% of doc questions. Two-hop
questions ("who leads the team that owns X?") are retrieved with multi_hop, which puts the bridge document
(the team page) right after the top chunk. For the yes/no drug-interaction questions the answer word can't appear
in any document (it is inferred from the two drugs' class rules), so for them the evidence is both drugs' pages.
"""
from __future__ import annotations

import json
import re

import pytest

from components.rag import RAG
from config import load_config

ITEMS = [i for i in json.load(open("eval/dataset.json")) if i["needs_docs"]]


@pytest.fixture(scope="module")
def rag() -> RAG:
    return RAG(load_config("mock"), prefer_chroma=False)


def evidence_found(item: dict, chunks: list[dict]) -> bool:
    """Gold answer (or, for inferred yes/no answers, both source documents) in the given chunks."""
    golds = [g.strip().lower() for g in item["expected_answer"].split("|")]
    if golds[0] in ("yes", "no"):
        drugs = re.findall(r"\b([A-Z][a-z]+)\b", item["query"].split(" can ", 1)[1])[:2]
        return all(any(d.lower() in c["source"] for c in chunks) for d in drugs)
    text = " ".join(c["text"] for c in chunks).lower().replace(",", "")
    for g in golds:
        if item["answer_type"] == "numeric":
            n = re.search(r"-?\d[\d,]*\.?\d*", g)
            if n and re.search(rf"(?<![\d.]){re.escape(n.group().replace(',', ''))}(?![\d])", text):
                return True
        elif re.search(rf"(?<!\w){re.escape(g)}(?!\w)", text):
            return True
    return False


def test_gold_in_top3_for_at_least_95_percent(rag: RAG) -> None:
    hits = [evidence_found(i, rag.run(i["query"], {"top_k": 3, "multi_hop": True})["metadata"]["chunks"][:3])
            for i in ITEMS]
    missed = [i["id"] for i, h in zip(ITEMS, hits) if not h]
    assert len(ITEMS) >= 40
    assert sum(hits) / len(hits) >= 0.95, f"recall@3 {sum(hits)}/{len(hits)}; missed {missed}"


def test_single_hop_questions_need_no_multi_hop(rag: RAG) -> None:
    single = [i for i in ITEMS if not re.search(r"team (that|responsible)", i["query"])]
    hits = [evidence_found(i, rag.run(i["query"], {"top_k": 3})["metadata"]["chunks"][:3]) for i in single]
    assert sum(hits) / len(hits) >= 0.95


def test_noise_hops_are_dropped_and_bridge_ranks_second(rag: RAG) -> None:
    r = rag.run("Who leads the team that owns Helix Atlas Max?", {"top_k": 3, "multi_hop": True})
    srcs = [c["source"] for c in r["metadata"]["chunks"]]
    assert srcs[0] == "prod-helix-atlas-max.md" and srcs[1] == "team-halcyon.md"
    assert "prod-helix-lumen.md" not in srcs                      # 'Helix Systems' is on every page: below the floor


def test_chunk_schema_and_similarity(rag: RAG) -> None:
    r = rag.run("What is the refund window for Helix Atlas Pro?", {"top_k": 3})
    for c in r["metadata"]["chunks"]:
        assert set(c) == {"id", "text", "source", "similarity"} and 0 <= c["similarity"] <= 1
    assert r["metadata"]["relevant"] and r["cost_usd"] == 0
