"""eval/public.py: the public benchmark subsets (GSM8K, Natural Questions, PubMedQA, optional TriviaQA)."""
import json

import pytest

from eval import public as P
from eval.scoring import score_item


@pytest.fixture
def raw(tmp_path):
    r = tmp_path / "raw"
    r.mkdir()
    (r / P.SOURCES["gsm8k"][0]).write_text("".join(json.dumps(
        {"question": f"Sam has {i} apples and buys 3 more. How many now?", "answer": f"{i} + 3 = {i + 3}\n#### {i + 3:,}"})
        + "\n" for i in range(1000, 1100)))
    (r / P.SOURCES["nq_open"][0]).write_text("".join(json.dumps(
        {"question": f"who wrote book {i}", "answer": [f"Author {i}", f"A. {i}"]}) + "\n" for i in range(100))
        + json.dumps({"question": "bad", "answer": ["a|b"]}) + "\n")
    (r / P.SOURCES["pubmedqa"][0]).write_text(json.dumps({
        str(10_000 + i): {"QUESTION": f"Does drug {i} help?", "CONTEXTS": ["Background " * 400, "Results."],
                          "final_decision": ["yes", "no", "maybe"][i % 3]} for i in range(100)}))
    return r


def test_build_writes_fixed_subsets(raw, tmp_path):
    out = tmp_path / "out"
    counts = P.build(raw, out, n=20)
    assert counts == {"gsm8k": 20, "nq_open": 20, "pubmedqa": 20}
    again = P.build(raw, tmp_path / "out2", n=20)                      # same seed: same questions
    assert again == counts and (out / "gsm8k.jsonl").read_text() == (tmp_path / "out2" / "gsm8k.jsonl").read_text()


def test_item_shape_tiers_and_gold(raw, tmp_path):
    P.build(raw, tmp_path / "out", n=20)
    items = P.load_public(directory=tmp_path / "out")
    assert len(items) == 60 and {i["split"] for i in items} == {"public"}
    by = {i["source"]: i for i in items}
    assert by["gsm8k"]["answer_type"] == "numeric" and "," not in by["gsm8k"]["expected_answer"]
    assert by["gsm8k"]["tier"] == "moderate" and by["nq_open"]["tier"] == "easy" and by["pubmedqa"]["tier"] == "high_risk"
    assert "|" in by["nq_open"]["expected_answer"]                    # every listed answer counts
    assert by["pubmedqa"]["expected_answer"] in ("yes", "no", "maybe") and "Context:" in by["pubmedqa"]["query"]
    assert len(by["pubmedqa"]["query"]) < P.CONTEXT_CHARS + 200        # abstract truncated
    assert all(score_item(i, i["expected_answer"].split("|")[0], judge=False).correct for i in items)


def test_answers_containing_a_pipe_are_dropped(raw, tmp_path):
    P.build(raw, tmp_path / "out", n=200)
    assert not any("a|b" in i["expected_answer"] for i in P.load_public(["nq_open"], tmp_path / "out"))


def test_triviaqa_is_picked_up_when_its_file_is_added(raw, tmp_path):
    (raw / "unfiltered-web-dev.json").write_text(json.dumps({"Data": [
        {"Question": f"Which planet is number {i}?", "Answer": {"Value": f"Planet {i}", "Aliases": [f"P{i}"]}}
        for i in range(30)]}))
    counts = P.build(raw, tmp_path / "out", n=10)
    assert counts["triviaqa"] == 10
    it = P.load_public(["triviaqa"], tmp_path / "out")[0]
    assert it["tier"] == "easy" and it["expected_answer"].count("|") == 1


def test_committed_subsets_load_and_score_themselves():
    items = P.load_public()
    assert {i["source"] for i in items} >= {"gsm8k", "nq_open", "pubmedqa"}
    assert all(score_item(i, i["expected_answer"].split("|")[0], judge=False).correct for i in items)


def test_simulator_keeps_public_and_own_wrong_answers_apart():
    from components.simulator import reference, references, wrong_answer

    own = reference("What is the capital of Kenya?")
    pub = next(r for r in references().values() if r.get("source") == "nq_open")
    nq_golds = {g for r in references().values() if r.get("source") == "nq_open" for g in r["gold"]}
    own_golds = {g for r in references().values() if r.get("source") is None for g in r["gold"]}
    for seed in range(20):
        if own is not None:
            assert wrong_answer(own, "small", "What is the capital of Kenya?", seed) not in nq_golds - own_golds
        assert wrong_answer(pub, "small", "q", seed) not in own_golds - nq_golds
