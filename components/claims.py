"""Claim-level verification for answers built on retrieved documents (RAG).

The grounding signal (confidence.grounding_score) asks one question of the whole answer: how many of its words
appear anywhere in the retrieved text. A long answer can then pass while one of its sentences is made up, or a
number is wrong. This module checks each claim on its own:

1. **Split** the answer into claims: sentences, then clauses joined by ";". A short answer ("45 days") is one claim,
   read together with the question ("refund window for Helix Atlas Pro → 45 days"), since the answer alone has no
   subject to check.
2. **Find evidence**: the retrieved sentence that shares the most content words with the claim (and, for a short
   answer, with the question).
3. **Verdict**, per claim:
   * ``supported``     every number and ≥ 80 % of the content words are in that sentence;
   * ``partial``       ≥ 50 % of the content words, numbers present;
   * ``contradicted``  the best evidence sentence is clearly about the same thing (≥ 50 % of the non-number words)
                       but states a *different* number where the claim states one ("45 days" vs "30 days");
   * ``unsupported``   nothing in the retrieved text backs it.
   With ``llm=True`` (live mode only; off by default), the claims the word check could not confirm are sent once
   to the verifier model with their evidence, so paraphrases are not marked unsupported.

``check_claims`` returns a ``ClaimReport``: every claim with its verdict, score, source document and evidence
sentence, plus ``supported_share`` and ``contradicted``. confidence.py uses it: a contradicted claim caps the
confidence (``confidence.claim_contradicted_cap``) so the router escalates instead of answering, and for answers
with two or more claims the grounding signal becomes the smaller of the word-coverage score and the supported share.
The report is in the confidence detail of every RAG answer (the trace, the logs, the API and the dashboard).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

STOP = set("the a an of to for is are was were be been in on at by with and or as it its this that what which who "
           "how much many does do i you per our their there your can could should would will must may not no yes "
           "than then into from has have had also any all each".split())
NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
HEDGES = re.compile(r"^(i hope|let me know|in summary|note that|please (note|consult)|according to the (docs|documents)"
                    r"(?: provided)?[,.]?$)", re.I)


@dataclass
class Claim:
    """One claim and how well the retrieved text supports it."""
    text: str
    verdict: str                      # supported | partial | contradicted | unsupported
    score: float                      # 0-1 support
    evidence: str = ""                # the best retrieved sentence
    source: str = ""                  # its document
    detail: str = ""
    checked_by: str = "words"         # words | llm


@dataclass
class ClaimReport:
    """All claims of one answer."""
    claims: list = field(default_factory=list)
    supported_share: float = 1.0      # supported (partial counts half) / all claims
    contradicted: int = 0
    method: str = "words"

    def to_dict(self) -> dict:
        """JSON-ready."""
        return {"claims": [asdict(c) for c in self.claims], "supported_share": self.supported_share,
                "contradicted": self.contradicted, "method": self.method, "n": len(self.claims)}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()


def _stem(w: str) -> str:
    """Crude folding of plural and past-tense endings: owns / owned → own, windows → window."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def _words(s: str) -> list:
    return [_stem(w) for w in re.findall(r"[a-z][a-z'-]+", _norm(s)) if w not in STOP]


def _nums(s: str) -> list:
    return [float(n.replace("$", "").replace(",", "").rstrip("%")) for n in NUM.findall(s)]


def split_claims(answer: str) -> list:
    """The answer's claims: sentences, then ';' clauses; filler ("I hope this helps") dropped."""
    text = re.sub(r"\s+", " ", answer or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|;\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip(" -•*")
        if p and not HEDGES.match(p) and (len(_words(p)) >= 1 or _nums(p)):
            out.append(p)
    return out


def sentences(chunks: list) -> list:
    """(sentence, source) for every sentence of the retrieved chunks."""
    out = []
    for c in chunks or []:
        for s in re.split(r"(?<=[.!?])\s+", str(c.get("text", ""))):
            s = s.strip().lstrip("# ").strip()
            if len(s) > 3:
                out.append((s, str(c.get("source", ""))))
    return out


def _judge(claim: str, numbers: list, words: list, sents: list) -> Claim:
    """Word / number check of one claim against the retrieved sentences."""
    if not sents:
        return Claim(claim, "unsupported", 0.0, detail="nothing retrieved")
    best, best_cov, best_src = "", -1.0, ""
    for s, src in sents:
        sw = set(_words(s))
        cov = sum(1 for w in words if w in sw) / max(1, len(words))
        sn = _nums(s)
        cov_n = sum(1 for n in numbers if any(abs(n - m) < 1e-9 for m in sn)) / max(1, len(numbers)) if numbers else 1.0
        key = cov + (0.5 * cov_n if numbers else 0.0)
        if key > best_cov:
            best, best_cov, best_src = s, key, src
    sw, sn = set(_words(best)), _nums(best)
    word_cov = sum(1 for w in words if w in sw) / max(1, len(words)) if words else 1.0
    num_ok = all(any(abs(n - m) < 1e-9 for m in sn) for n in numbers)
    if numbers and not num_ok and sn and word_cov >= 0.5 and (not _units(claim) or _units(claim) & _units(best)):
        return Claim(claim, "contradicted", 0.0, best, best_src,
                     f"the source says {', '.join(f'{m:g}' for m in sn)}, the claim {', '.join(f'{n:g}' for n in numbers)}")
    score = round(0.6 * word_cov + 0.4 * (1.0 if num_ok else 0.0), 3) if numbers else round(word_cov, 3)
    verdict = ("supported" if num_ok and word_cov >= 0.8 else "partial" if num_ok and word_cov >= 0.5
               else "unsupported")
    return Claim(claim, verdict, score, best if word_cov > 0 else "", best_src if word_cov > 0 else "",
                 f"{int(round(word_cov * len(words)))}/{len(words)} key words"
                 + (f", numbers {'found' if num_ok else 'missing'}" if numbers else ""))


UNIT_RE = re.compile(r"(\$)?\d[\d,]*(?:\.\d+)?\s*(%|[a-z]+)?", re.I)
UNITS = {"%", "$", "percent", "day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours",
         "minute", "minutes", "mg", "g", "kg", "ml", "mcg", "km", "miles", "users", "seats", "gb", "tb"}


def _units(s: str) -> set:
    """Kinds of quantity in the text: '%', '$', or the unit word after a number ('days', 'mg')."""
    out = set()
    for m in UNIT_RE.finditer(s.lower()):
        if m.group(1):
            out.add("$")
        u = (m.group(2) or "").lower()
        if u in UNITS:
            out.add("%" if u == "percent" else u.rstrip("s") if u not in ("%", "ms") else u)
    return out


def _has_all(nums: list, sentence: str) -> bool:
    sn = _nums(sentence)
    return all(any(abs(n - m) < 1e-9 for m in sn) for n in nums)


def _short(claim: str, words: list, nums: list, question: str, sents: list) -> Claim:
    """A short answer, read with the question. Evidence: among the sentences closest to the question (the most of its
    key words, at least half), one that contains the answer's numbers if any does, else the closest. A different number counts as a
    contradiction only when that sentence clearly covers the question (≥ 75 % of its key words) and states the same
    kind of quantity (days vs days, mg vs mg, % vs %): a wrong contradiction would block a right answer."""
    q = [w for w in _words(question) if w not in words]
    if not sents or not q:
        return _judge(claim, nums, words, sents)

    def qcov(s: str) -> float:
        sw = set(_words(s))
        return sum(1 for w in q if w in sw) / len(q)

    def own(s: str) -> float:
        sw = set(_words(s))
        return sum(1 for w in words if w in sw) / len(words) if words else 1.0

    about = [(s, src) for s, src in sents if qcov(s) >= 0.5]
    if not about:
        best_cov = max(qcov(s) for s, _ in sents)
        return Claim(claim, "unsupported", 0.0, detail=f"no retrieved sentence is about the question "
                                                         f"({best_cov:.0%} of its key words at best)")
    top = max(qcov(s) for s, _ in about)
    if nums:                                         # support must come from the sentences closest to the question:
        with_nums = [(s, src) for s, src in about    # "Nimbus Pro: 90 days" doesn't support an answer about Nimbus Max
                     if _has_all(nums, s) and qcov(s) >= top - 1e-9]
        if with_nums:
            s, src = max(with_nums, key=lambda it: (qcov(it[0]), own(it[0])))
            o = own(s)
            verdict = "supported" if o >= 0.5 or not words else "partial"
            return Claim(claim, verdict, round(0.5 + 0.5 * o, 3), s, src,
                         f"number found in a sentence about the question; {int(round(o * len(words)))}/{len(words)} "
                         "answer words there")
    s, src = max(about, key=lambda it: (qcov(it[0]), own(it[0])))
    o, cov = own(s), qcov(s)
    if nums:
        u_ans, u_src = _units(claim), _units(s)
        same_kind = bool(u_ans & u_src) if u_ans else bool(_nums(s))
        if cov >= 0.75 and _nums(s) and same_kind:
            return Claim(claim, "contradicted", 0.0, s, src,
                         f"the sentence about the question says {', '.join(f'{m:g}' for m in _nums(s))}, "
                         f"the answer {', '.join(f'{n:g}' for n in nums)}")
        return Claim(claim, "unsupported", round(0.3 * o, 3), s, src,
                     "the answer's number is not in any sentence about the question")
    verdict = "supported" if o >= 0.8 else "partial" if o >= 0.5 else "unsupported"
    return Claim(claim, verdict, round(o, 3), s, src,
                 f"{int(round(o * len(words)))}/{len(words)} answer words in the sentence about the question")


def check_claims(answer: str, chunks: Optional[list], question: str = "", llm: bool = False,
                 cfg: Optional[Any] = None) -> Optional[ClaimReport]:
    """Claim-by-claim support of ``answer`` in the retrieved ``chunks``; None when nothing was retrieved or the answer
    has no checkable claim (yes / no, an abstention)."""
    from confidence import is_abstention

    if not chunks or not answer or is_abstention(answer) or _norm(answer).strip(".") in ("yes", "no"):
        return None
    parts = split_claims(answer)
    if not parts:
        return None
    sents = sentences(chunks)
    short = len(parts) == 1 and len(_words(parts[0])) + len(_nums(parts[0])) <= 6
    claims = []
    for p in parts:
        words = _words(p)
        nums = _nums(p)
        if short and question:          # "45 days" means nothing alone: find the sentence about the QUESTION,
            c = _short(p, words, nums, question, sents)   # then check the answer against that sentence
            claims.append(c)
        else:
            claims.append(_judge(p, nums, words, sents))
    method = "words"
    if llm and cfg is not None and getattr(cfg, "mode", "mock") != "mock":
        if _llm_recheck(claims, cfg):
            method = "words+llm"
    n = len(claims)
    share = sum(1.0 if c.verdict == "supported" else 0.5 if c.verdict == "partial" else 0.0 for c in claims) / n
    return ClaimReport(claims, round(share, 3), sum(c.verdict == "contradicted" for c in claims), method)


CLAIM_SYSTEM = ("You check claims against source text. For each numbered claim, reply with its verdict: "
                "\"supported\" (the sources state it), \"contradicted\" (the sources state something incompatible) or "
                "\"unsupported\" (the sources don't say). Return JSON only: {\"verdicts\": [\"supported\", ...]}.")


def _llm_recheck(claims: list, cfg: Any) -> bool:
    """Send the claims the word check could not confirm to the verifier model, once; True when it answered."""
    from components.base import parse_json
    from components.providers import ProviderError, get_provider

    todo = [c for c in claims if c.verdict in ("unsupported", "partial")]
    if not todo:
        return False
    user = "\n".join(f"{i + 1}. CLAIM: {c.text}\n   SOURCE: {c.evidence or '(no matching sentence)'}"
                     for i, c in enumerate(todo))
    try:
        r = get_provider(cfg.verifier, cfg).complete(cfg.verifier, CLAIM_SYSTEM, user)
        verdicts = parse_json(r.text).get("verdicts") or []
    except (ProviderError, ValueError, json.JSONDecodeError, AttributeError):
        return False
    for c, v in zip(todo, verdicts):
        v = str(v).lower().strip()
        if v in ("supported", "contradicted", "unsupported"):
            c.verdict, c.checked_by = v, "llm"
            c.score = {"supported": 1.0, "contradicted": 0.0, "unsupported": 0.0}[v]
    return True
