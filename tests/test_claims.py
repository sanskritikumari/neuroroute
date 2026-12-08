"""components/claims.py: claim-level verification of RAG answers, and how confidence, the UI and the API use it."""
from types import SimpleNamespace

import pytest

from components.claims import check_claims, split_claims
from config import load_config

CHUNKS = [
    {"source": "prod-helix-nimbus-max.md", "similarity": 0.8,
     "text": "Helix Nimbus Max is a Helix Systems subscription product priced at $49 per month. Customers of Helix "
             "Nimbus Max may request a full refund within 60 days of purchase. Helix Nimbus Max carries an uptime SLA "
             "of 99.5% and is owned by Team Orion."},
    {"source": "prod-helix-nimbus-pro.md", "similarity": 0.6,
     "text": "Helix Nimbus Pro is priced at $49 per month. Customers of Helix Nimbus Pro may request a full refund "
             "within 90 days of purchase. Helix Nimbus Pro carries an uptime SLA of 99.95% and is owned by Team Basalt."},
    {"source": "drug-brivastat.md", "similarity": 0.5,
     "text": "The maximum daily dose of Brivastat for adults is 400 mg. Brivastat must not be co-administered with any "
             "anticoagulant."},
]


def verdict(answer, question):
    return check_claims(answer, CHUNKS, question).claims[0].verdict


def test_split_into_claims_and_drop_filler():
    parts = split_claims("The dose is 400 mg. It must not be combined with anticoagulants; check with a doctor. "
                         "I hope this helps")
    assert parts == ["The dose is 400 mg.", "It must not be combined with anticoagulants", "check with a doctor."]
    assert split_claims("") == []


@pytest.mark.parametrize("answer,question,expected", [
    ("60 days", "How long is the refund window for Helix Nimbus Max?", "supported"),
    ("99.5", "What availability percentage is guaranteed for Helix Nimbus Max?", "supported"),   # paraphrased question
    ("$49", "How much does Helix Nimbus Max cost per month?", "supported"),
    ("Team Orion", "Which team owns Helix Nimbus Max?", "supported"),
    ("400 mg", "What is the maximum daily dose of Brivastat for adults?", "supported"),
    ("150 mg", "What is the maximum daily dose of Brivastat for adults?", "contradicted"),
    ("$29", "How much does Helix Nimbus Max cost per month?", "contradicted"),
    # another product's fact is not support for this one's, but nor is it a sure contradiction
    ("90 days", "How long is the refund window for Helix Nimbus Max?", "unsupported"),
    ("Paris", "What is the capital of France?", "unsupported"),
])
def test_short_answers_are_read_with_their_question(answer, question, expected):
    assert verdict(answer, question) == expected


def test_a_right_answer_is_never_contradicted_by_an_unrelated_number():
    """Regression: the question shares more words with the PRICE sentence ($49) than with the SLA sentence (99.5%),
    yet the right answer must not be marked contradicted."""
    r = check_claims("99.5", CHUNKS, "What availability percentage is guaranteed for Helix Nimbus Max?")
    assert r.contradicted == 0


def test_long_answer_claim_by_claim():
    r = check_claims("The maximum daily dose of Brivastat for adults is 400 mg. Brivastat must not be co-administered "
                     "with any anticoagulant. It is also safe in pregnancy.", CHUNKS, "Brivastat dosing?")
    assert [c.verdict for c in r.claims] == ["supported", "supported", "unsupported"]
    assert r.supported_share == pytest.approx(2 / 3, abs=0.01) and r.claims[0].source == "drug-brivastat.md"
    bad = check_claims("The maximum daily dose of Brivastat for adults is 600 mg.", CHUNKS, "Brivastat dosing?")
    assert bad.contradicted == 1 and "400" in bad.claims[0].detail


@pytest.mark.parametrize("answer", ["Yes", "no.", "I don't know", ""])
def test_nothing_to_check(answer):
    assert check_claims(answer, CHUNKS, "q") is None
    assert check_claims("45 days", [], "q") is None


def test_contradicted_claim_caps_confidence_and_partial_support_lowers_grounding():
    from confidence import ConfidenceScorer

    cfg = load_config("mock")
    sc = ConfidenceScorer(cfg, {})
    kw = dict(chunks=CHUNKS, logprobs={"avg_prob": 0.99}, self_reported=0.99, mode="never")
    ok = sc.score("What is the maximum daily dose of Brivastat for adults?", "400 mg", **kw)
    bad = sc.score("What is the maximum daily dose of Brivastat for adults?", "150 mg", **kw)
    assert ok.claims["contradicted"] == 0 and bad.claims["contradicted"] == 1
    assert bad.score <= cfg.confidence.claim_contradicted_cap < ok.score
    long_answer = ("The maximum daily dose of Brivastat for adults is 400 mg. Brivastat must not be co-administered "
                   "with any anticoagulant. It is also safe in pregnancy. It cures headaches.")
    r = sc.score("Brivastat?", long_answer, **kw)
    assert r.signals["grounding"].value == pytest.approx(r.claims["supported_share"])
    assert "claims" in r.signals["grounding"].detail


def test_claim_check_can_be_switched_off():
    from confidence import ConfidenceScorer

    cfg = load_config("mock")
    cfg.confidence.claim_check = False
    r = ConfidenceScorer(cfg, {}).score("What is the maximum daily dose of Brivastat for adults?", "150 mg",
                                        chunks=CHUNKS, mode="never")
    assert r.claims is None


def test_llm_recheck_in_live_mode(monkeypatch):
    import components.providers as P

    cfg = load_config("live")
    reply = SimpleNamespace(text='{"verdicts": ["supported"]}')
    monkeypatch.setattr(P, "get_provider", lambda spec, cfg: SimpleNamespace(complete=lambda *a, **k: reply))
    r = check_claims("Brivastat is fine with blood thinners at low doses.", CHUNKS, "q", llm=True, cfg=cfg)
    assert r.method == "words+llm" and r.claims[0].checked_by == "llm" and r.claims[0].verdict == "supported"
    mock = check_claims("Brivastat is fine with blood thinners at low doses.", CHUNKS, "q", llm=True,
                        cfg=load_config("mock"))
    assert mock.method == "words"                  # mock mode never calls a model for this


def test_claims_in_the_ui_and_the_api():
    from api import completion_body
    from ui.view import claims_html

    rep = check_claims("The maximum daily dose of Brivastat for adults is 600 mg.", CHUNKS, "q").to_dict()
    html = claims_html({"claims": rep})
    assert "contradicted by the sources" in html and "nr-st-contradicted" in html and "<svg" in html
    assert "drug-brivastat.md" in html
    assert claims_html({}) == ""
    r = {"query_id": "x", "answer": "600 mg", "trace": [], "status": "low_confidence", "final_tier": "rag_medium",
         "confidence": 0.3, "threshold": 0.9, "met_threshold": False, "risk": 0.8, "risk_tier": "high",
         "total_cost_usd": 0.001, "total_latency_ms": 900, "escalated": False, "confidence_detail": {"claims": rep}}
    assert completion_body(r, "neuroroute")["neuroroute"]["claims"]["contradicted"] == 1


def test_claims_eval_beats_whole_answer_grounding():
    from scripts.claims_eval import build, evaluate

    res = evaluate(build(per_doc=1))
    cl = res["claim_level"]
    assert cl["detected_wrong_number"] == 1.0 and cl["false_alarms"] == 0.0
    best_g = max(v["detected"] - v["false_alarms"] for v in res["grounding"].values())
    assert cl["detected"] - cl["false_alarms"] > best_g
