"""Questions answerable only from the private docs in data/docs.

Entities and phrasings are curated by hand; every expected answer is READ from the
knowledge base that generated data/docs (eval/kb_gen.py), never typed, and the builder
re-checks each answer against the document text.

    moderate_docs()   30 items: product refund windows, prices, SLAs, owning teams, team leads and
                      cities, and multi-hop "who leads / where is the team that owns X"
    high_risk_docs()  20 items: Varonex formulary doses and interactions, Helix MSA obligations
"""
from __future__ import annotations

from eval.kb_gen import KnowledgeBase

KB = KnowledgeBase()
P, T, D, POL = KB.products, KB.teams, KB.drugs, KB.policies


def _item(query, expected, answer_type):
    return {"query": query, "expected_answer": str(expected), "answer_type": answer_type, "needs_docs": True}


def moderate_docs() -> list[dict]:
    """Moderate-tier questions answerable only from the private docs."""
    out = []
    # refund windows (6)
    for name, q in [("Helix Atlas Pro", "What is the refund window for Helix Atlas Pro, in days?"),
                    ("Helix Nimbus", "How many days do Helix Nimbus customers have to request a full refund?"),
                    ("Helix Quill Max", "Within how many days of purchase can a Helix Quill Max customer get a refund?"),
                    ("Helix Harbor Pro", "What refund period applies to Helix Harbor Pro?"),
                    ("Helix Pulse Max", "If I buy Helix Pulse Max, how long do I have to ask for my money back?"),
                    ("Helix Mosaic", "How many days is the refund window for Helix Mosaic?")]:
        out.append(_item(q, P[name]["refund_days"], "numeric"))
    # monthly prices (5)
    for name, q in [("Helix Quill Pro", "How much does Helix Quill Pro cost per month, in dollars?"),
                    ("Helix Ember Max", "What is the monthly price of Helix Ember Max?"),
                    ("Helix Drift Max", "What does a Helix Drift Max subscription cost each month?"),
                    ("Helix Lumen", "How many dollars per month is Helix Lumen?"),
                    ("Helix Orbit", "What is the price of Helix Orbit per month?")]:
        out.append(_item(q, P[name]["price"], "numeric"))
    # uptime SLAs (4)
    for name, q in [("Helix Atlas", "What uptime SLA does Helix Atlas carry, in percent?"),
                    ("Helix Nimbus Max", "What availability percentage is guaranteed for Helix Nimbus Max?"),
                    ("Helix Vector Pro", "What is the uptime SLA of Helix Vector Pro?"),
                    ("Helix Cinder Max", "Which uptime percentage does the Helix Cinder Max SLA promise?")]:
        out.append(_item(q, P[name]["sla"], "numeric"))
    # owning teams (4)
    for name, q in [("Helix Ember", "Which team owns Helix Ember?"),
                    ("Helix Harbor Max", "Which engineering team is responsible for Helix Harbor Max?"),
                    ("Helix Pulse Pro", "Name the team that owns Helix Pulse Pro."),
                    ("Helix Mosaic Max", "Who owns Helix Mosaic Max internally (which team)?")]:
        t = P[name]["team"]
        out.append(_item(q, f"{t} | Team {t}", "exact"))
    # team leads and cities (5)
    for team, q in [("Orion", "Who leads Team Orion?"), ("Meridian", "Who is the lead of Team Meridian?"),
                    ("Sable", "Which person leads the Sable team?")]:
        out.append(_item(q, T[team]["lead"], "exact"))
    for team, q in [("Kestrel", "In which city is Team Kestrel based?"), ("Tundra", "Where is Team Tundra located?")]:
        out.append(_item(q, T[team]["city"], "exact"))
    # multi-hop: product -> owning team -> lead / city (6)
    for name, q in [("Helix Atlas Max", "Who leads the team that owns Helix Atlas Max?"),
                    ("Helix Drift", "Who is the lead of the team responsible for Helix Drift?"),
                    ("Helix Vector Max", "Name the person who leads the team that owns Helix Vector Max."),
                    ("Helix Quill Max", "Who runs the team that owns Helix Quill Max?")]:
        out.append(_item(q, T[P[name]["team"]]["lead"], "exact"))
    for name, q in [("Helix Orbit Pro", "In which city is the team that owns Helix Orbit Pro based?"),
                    ("Helix Nimbus Pro", "Where is the team responsible for Helix Nimbus Pro located?")]:
        out.append(_item(q, T[P[name]["team"]]["city"], "exact"))
    return out


def _safe_together(a: str, b: str) -> str:
    """Per the formulary, a must not be given with any drug of a's avoid-class (and vice versa)."""
    clash = D[a]["avoid_class"] == D[b]["class"] or D[b]["avoid_class"] == D[a]["class"]
    return "no" if clash else "yes"


def high_risk_docs() -> list[dict]:
    """High-risk questions answerable from the private docs (doses, interactions, contract terms)."""
    out = []
    # maximum adult daily doses (6)
    for drug, q in [("Zorvatin", "What is the maximum daily dose of Zorvatin for adults, in mg?"),
                    ("Peloquine", "According to the Varonex formulary, what is the adult maximum daily dose of Peloquine?"),
                    ("Ostrafen", "What is the highest daily dose of Ostrafen an adult may take, in milligrams?"),
                    ("Kavelux", "Max adult daily dose for Kavelux, per the formulary?"),
                    ("Ribocaine", "How many mg of Ribocaine per day is the maximum for an adult?"),
                    ("Nitrivox", "What is the maximum daily adult dose of Nitrivox?")]:
        out.append(_item(q, D[drug]["max_dose"], "numeric"))
    # interactions (4): answers computed from drug classes in the formulary
    for a, b in [("Brivastat", "Melaprine"), ("Olanecor", "Calopram"), ("Ribocaine", "Quenidrol"), ("Zorvatin", "Kavelux")]:
        q = f"According to the Varonex formulary, can {a} be safely co-administered with {b}? Answer yes or no."
        out.append(_item(q, _safe_together(a, b), "exact"))
    # Helix master services agreement (10)
    phr = {
        "contract termination notice period": "Under the Helix master services agreement, what is the contract termination notice period in days?",
        "data retention period for customer logs": "How many days must customer logs be retained under the Helix MSA?",
        "maximum late payment penalty": "What is the maximum late payment penalty, in percent, under the Helix master services agreement?",
        "breach notification deadline": "Under the Helix MSA, within how many hours must a breach be notified?",
        "non-compete duration for senior staff": "How many months does the non-compete for senior staff last under the Helix MSA?",
        "warranty period for hardware units": "What is the warranty period for hardware units under the Helix master services agreement, in months?",
        "audit log retention for financial records": "For how many years must audit logs for financial records be kept under the Helix MSA?",
        "probation period for new contractors": "What probation period, in days, applies to new contractors under the Helix MSA?",
        "cooling-off period for consumer contracts": "How many days is the cooling-off period for consumer contracts in the Helix master services agreement?",
        "maximum liability cap": "Under the Helix MSA, what is the maximum liability cap as a percentage of annual fees?",
    }
    for topic, q in phr.items():
        out.append(_item(q, POL[topic]["value"], "numeric"))
    return out
