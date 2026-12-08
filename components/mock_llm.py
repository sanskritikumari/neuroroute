"""Offline mock LLM (LLM_PROVIDER=mock): prompt handling for every role.

Answers and verdicts for questions with a reference answer come from the deterministic simulator
(components/simulator.py, parameters in config.MockConfig): skill-, context- and difficulty-dependent accuracy.
Any other question falls back to the rules below, which read the context (retrieved chunks, calculator results,
OCR text): the "small" role reads one passage and is over-confident; "large" / "verifier" can chain two passages and
decline when information is missing. Latency and tokens are computed by components/providers.MockProvider.
Not a language model: results are SIMULATED and say nothing about real model quality.
"""
from __future__ import annotations

import hashlib
import json
import re

from .prompts import EXTRACT_SYSTEM, VERIFY_SYSTEM
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from config import MockConfig

STOP = set("the a an of to for is are was what which who how many much does do in on at by with and or per our "
           "be can it its this that from as any into within under".split())
FACTS = {"capital of france": "Paris", "capital of japan": "Tokyo", "capital of kenya": "Nairobi",
         "capital of peru": "Lima", "capital of germany": "Berlin", "capital of india": "New Delhi",
         "capital of canada": "Ottawa", "capital of australia": "Canberra", "capital of norway": "Oslo",
         "chemical symbol for gold": "Au", "chemical symbol for iron": "Fe", "chemical symbol for sodium": "Na",
         "chemical symbol for silver": "Ag", "berlin wall fall": "1989", "first moon landing": "1969"}
WORDS = {"twice": "2 *", "double": "2 *", "triple": "3 *", "half of": "0.5 *", "quarter of": "0.25 *"}


def _h(*parts) -> float:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2**32


def _toks(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9.]+", s.lower()) if w not in STOP and len(w) > 1}


def _span(q: str, sent: str) -> str:
    pats = [(r"refund", r"within (\d+ days)"), (r"cost|price", r"(\$\d+)"), (r"sla|uptime", r"SLA of ([\d.]+%)"),
            (r"team", r"owned by Team ([A-Z][a-z]+)"), (r"lead", r"led by ([A-Z][a-z]+ [A-Z][a-z]+)"),
            (r"city|based", r"based in ([A-Z][a-z]+)"), (r"dose", r"is (\d+ mg)"), (r".", r"\bis (\d+ [a-z ]+?)\.")]
    for qp, sp in pats:
        if re.search(qp, q):
            m = re.search(sp, sent)
            if m:
                return m.group(1).strip()
    return sent


def _answer(role: str, q: str, ctx: str) -> tuple[str, float]:
    strong, ql = role in ("medium", "large", "verifier"), q.lower()
    m = re.search(r"\[calculator\][^=]*=\s*(-?[\d.]+)", ctx)
    if m:
        return m.group(1), 0.95
    m = re.fullmatch(r".*?(-?\d{1,3})\s*([+\-*])\s*(-?\d{1,3})\s*(=\s*\?|\?|\.)?\s*", q)
    if m:
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        return str(a + b if op == "+" else a - b if op == "-" else a * b), 0.95
    if re.search(r"\d{3,}", q) and re.search(r"times|minus|plus|divided|[*/]", ql):
        return ("I don't know", 0.3) if strong else (str(sum(map(int, re.findall(r"\d+", q))) % 99991), 0.8)
    chunks = re.findall(r"\[source:[^\]]*\]\n(.+)", ctx)
    # OCR text from an attached image: pick the labelled amount the question asks about (e.g. "TOTAL 19.93")
    ocr = " ".join(c for c in re.findall(r"\[source: image[^\]]*\]\n(.+)", ctx))
    if ocr:
        for label in ("total", "subtotal", "tax", "amount due", "balance"):
            if label in ql:
                mm = re.search(rf"(?<![a-z]){label}\b(?:\s*\([^)]*\))?[^0-9$]*\$?(-?[\d,]+\.?\d*)", ocr.lower())
                if mm:
                    return mm.group(1).replace(",", ""), (0.9 if strong else 0.84)
    if chunks:
        sents = [s.strip() for c in chunks for s in re.split(r"(?<=[.!?])\s+", c) if s.strip()]
        qt = _toks(ql)
        best = max(sents, key=lambda s: len(qt & _toks(s)))
        if len(qt & _toks(best)) >= 2:
            if strong and re.search(r"\b(lead|leads|city|based)\b", ql):
                team = re.search(r"Team ([A-Z][a-z]+)", best)
                if team:
                    for s in sents:
                        mm = re.search(rf"Team {team.group(1)} is led by ([A-Z][a-z]+ [A-Z][a-z]+) and is based in ([A-Z][a-z]+)", s)
                        if mm:
                            return (mm.group(2) if ("city" in ql or "based" in ql) else mm.group(1)), 0.9
            return _span(ql, best), (0.86 if strong else 0.82)
    for k, v in FACTS.items():
        if all(w in ql for w in k.split()):
            return v, 0.92
    if re.search(r"\bhelix\b|\bmsa\b|formulary|\bdose\b", ql):
        return ("I don't know", 0.2) if strong else ("45 days", 0.8)
    return "I don't know", 0.25


def _extract(q: str) -> str:
    s = q.lower().replace(",", "")
    for w, rep in WORDS.items():
        s = s.replace(w, rep)
    s = re.sub(r"\bmultiplied by\b|\btimes\b", "*", s)
    s = re.sub(r"\bdivided by\b", "/", s)
    s = re.sub(r"\bplus\b|\badd(?:ed)?\b|\bmore\b", "+", s)
    s = re.sub(r"\bminus\b|\bsubtract(?:ed)?\b|\bless\b", "-", s)
    s = s.replace("$", "")
    s = re.sub(r"\b(\d+) (?:items|boxes|units) (?:at|for|cost(?:ing)?) (\d+(?:\.\d+)?)", r"( \1 * \2 )", s)
    s = re.sub(r"\)\s*each\s+and\s+", ") + ", s)
    s = re.sub(r"\band\b", "+", s)
    tokens = re.findall(r"\d+(?:\.\d+)?|[+\-*/()]", s)
    expr = " ".join(tokens).strip(" +-*/")
    return expr if re.search(r"\d\s*[+\-*/]\s*\d", expr) else ""


def _classify(user: str) -> dict:
    """Mock classifier: rough, independent rules so offline runs exercise the combiner."""
    img = "IMAGE ATTACHED: yes" in user
    q = user.split("QUERY:", 1)[-1].strip()
    ql = q.lower()
    hard = len(re.findall(r"\b(explain|why|prove|compare|derive|step by step)\b", ql)) + len(re.findall(r"\b(All|No) \w+ are\b", q))
    diff = min(0.95, 0.15 + 0.2 * hard + (0.25 if re.search(r"the (team|person) that", ql) else 0))
    med = re.search(r"dose|drug|mg\b|chest|numb|medication|ibuprofen|warfarin|co-administ", ql)
    leg = re.search(r"agreement|msa|contract|liabil|breach|legal", ql)
    fin = re.search(r"invest|stock|retirement|loan|mortgage|tax|portfolio", ql)
    cat = "medical" if med else "legal" if leg else "financial" if fin else "none"
    risk = {"medical": 0.85, "legal": 0.7, "financial": 0.7, "none": 0.1}[cat]
    return {"difficulty": round(diff, 2),
            "needs_retrieval": bool(re.search(r"helix|msa|master services|formulary|zorvatin|melaprine", ql)),
            "needs_tool": bool(re.search(r"\d{3,}", q) and re.search(r"times|minus|plus|divided|[*/]", ql))
                          or bool(re.search(r"\beach\b.*\btotal\b|\btotal\b.*\beach\b", ql)),
            "needs_vision": img and bool(re.search(r"\b(this|the|attached) (photo|image|picture|scan)", ql)),
            "risk": risk, "risk_category": cat, "reasoning": f"mock classifier: {cat} risk, difficulty {diff:.2f}"}


def mock_reply(role: str, system: str, user: str, mc: Optional[MockConfig] = None,
               sample: Optional[int] = None) -> tuple[str, float, bool]:
    """(reply text, mean token probability, whether the simulator answered from a reference)."""
    text, lp, sim = _reply(role, system, user, mc, sample)
    return text, lp, sim


def _reply(role: str, system: str, user: str, mc, sample) -> tuple[str, float, bool]:
    if system.startswith("You grade answers"):
        # mock judge: lexical key-point coverage (the same idea as the offline scoring fallback)
        ref = re.search(r"REFERENCE ANSWER:\s*(.+?)\n\nCANDIDATE ANSWER:", user, re.S).group(1)
        cand = user.split("CANDIDATE ANSWER:", 1)[-1].lower()
        points = [p for p in ref.split(";") if p.strip()]
        hit = sum(1 for p in points if len(_toks(p) & _toks(cand)) >= max(1, len(_toks(p)) // 2))
        sc = hit / len(points) if points else 0.0
        return json.dumps({"score": round(sc, 3), "reason": f"mock judge: {hit}/{len(points)} key points"}), 0.9, False
    if system.startswith("You classify user queries"):
        return json.dumps(_classify(user)), 0.9, False
    q = re.search(r"QUESTION:\s*(.+?)(\n\nPROPOSED ANSWER:|\Z)", user, re.S)
    question = q.group(1).strip() if q else user.strip()
    ctx = user.split("QUESTION:")[0].replace("CONTEXT:", "")
    if system == EXTRACT_SYSTEM:
        return json.dumps({"expression": _extract(user)}), 0.95, False
    if mc is not None:
        from .simulator import simulate_answer, simulate_verdict

        if system == VERIFY_SYSTEM:
            v = simulate_verdict(question, user.split("PROPOSED ANSWER:")[-1].strip(), ctx, mc)
            if v is not None:
                return json.dumps(v), 0.9, True
        else:
            s = simulate_answer(role, question, ctx, mc, sample)
            if s is not None:
                return json.dumps({"answer": s[0], "confidence": s[1]}), s[2], True
    ans, conf = _answer(role, question, ctx)
    if system == VERIFY_SYSTEM:
        proposed = user.split("PROPOSED ANSWER:")[-1].strip()
        unknown = ans.lower().startswith(("i don't", "unknown"))
        agree = ans.lower() in proposed.lower() or proposed.lower() in ans.lower()
        verdict = "uncertain" if unknown else ("correct" if agree else "incorrect")
        score = 0.5 if unknown else (0.9 if agree else 0.15)
        reason = {"correct": "matches the evidence", "incorrect": f"evidence points to '{ans}'",
                  "uncertain": "not enough evidence to judge"}[verdict]
        return json.dumps({"verdict": verdict, "score": score, "reason": reason}), 0.923, False
    jitter = 0.08 * (_h(question, "c", role) - 0.5)
    return json.dumps({"answer": ans, "confidence": round(min(0.99, max(0.01, conf + jitter)), 3)}), 0.923, False
