"""Scoring answers against eval/dataset.json.

    score_item(item, answer)                  -> ScoreResult(correct, score, method, detail, ...)
    score_answer(answer, expected, answer_type, query=..., judge=True)

Three methods, chosen by ``answer_type``:

  exact      normalised match (case, accents, punctuation, articles). ``expected_answer`` may list
             alternatives separated by " | ". The expected text may appear inside a longer answer as a
             whole-word sequence ("The capital is Paris." matches "Paris"). yes/no answers must LEAD
             the answer, so "no, ..." matches "no" but "I'd say yes and no" doesn't. A match that is
             negated ("not Paris", "it isn't Paris") or hedged with another option ("Paris or Lyon",
             "either Paris or Lyon") does not count.
  numeric    the number in the answer is compared with the expected number within a tolerance
             (``config.scoring``: 0.05 % relative or 0.005 absolute). Handles $, commas, %, units, signs
             and small number words. The FINAL number in the answer counts (GSM8K convention), and a
             leading number is also accepted ("0.05, i.e. 5 cents"). A negated number ("not 45, it's 30")
             never counts, and a hedge between two different values ("between 30 and 45", "30 or 45",
             "30–45") is wrong whatever the gold value.
  free_text  LLM-as-judge (``config.judge`` model, default Groq gpt-oss-120b) scores 0-1 against the
             reference's ";"-separated key points; correct when score >= 0.7. If the judge is off
             (``judge=False``) or fails, a lexical key-point coverage fallback is used and the result
             says so in ``method``.

Abstentions ("I don't know") are never correct. ``is_correct`` is kept for older callers.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

from config import CONFIG, Config

ANSWER_TYPES = ("exact", "numeric", "free_text")
STOP = set("a an the of to for is are was were be been in on at by with and or as it its this that what which who "
           "how do does can could should would will your you their there per than then into from not no yes".split())
NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "hundred": 100}
NUM_RE = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?")


@dataclass
class ScoreResult:
    correct: bool
    score: float                     # 0-1 (exact / numeric: 0 or 1; free text: judge or coverage score)
    method: str                      # exact | numeric | llm_judge | keypoint_fallback | abstention
    detail: str = ""
    judge_cost_usd: float = 0.0
    judge_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        """JSON-serialisable view of the score."""
        return asdict(self)


# ------------------------------------------------------------ normalisation
def strip_accents(s: str) -> str:
    """Remove diacritics (é → e)."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize(s: str) -> str:
    """Lower-case, strip accents, punctuation and leading articles, collapse whitespace."""
    s = strip_accents(str(s)).lower().replace(",", "")
    s = re.sub(r"[^\w.%$ -]", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def alternatives(expected: str) -> list[str]:
    """The accepted answers in an expected string ('a|b' → ['a', 'b'])."""
    return [a.strip() for a in str(expected).split("|") if a.strip()]


def is_abstention(answer: str) -> bool:
    """True when the answer declines to answer."""
    from confidence import is_abstention as _abs

    return _abs(answer)


# words that negate what follows (after normalize(): apostrophes become spaces, so "isn't" is "isn t");
# "no" is left out on purpose: "No, it is not allowed" leads with the answer "no"
NEGATION = r"(?:not|never|no longer|neither|nor|isn t|aren t|wasn t|weren t|doesn t|don t|didn t|cannot|can t)"


def _negated(before: str) -> bool:
    """True when the text just before a match negates it (a negation word, then at most two words)."""
    return bool(re.search(rf"\b{NEGATION}\s+(?:\w+\s+){{0,2}}$", before))


def _hedged(a: str, start: int, end: int) -> bool:
    """True when the match is offered as one of several options: "X or Y", "Y or X", "either X ..."."""
    return bool(re.match(r"\s+or\s+\w", a[end:]) or re.search(r"\b(?:or|either)\s+$", a[:start]))


# --------------------------------------------------------------------- exact
def exact_match(answer: str, expected: str) -> ScoreResult:
    """Normalised match against any accepted alternative (whole words; yes/no must lead the answer)."""
    a = normalize(answer)
    for alt in alternatives(expected):
        g = normalize(alt)
        if not g:
            continue
        if g in ("yes", "no"):
            if re.match(rf"^{g}\b", a):
                return ScoreResult(True, 1.0, "exact", f"answer leads with '{g}'")
            continue
        if a == g:
            return ScoreResult(True, 1.0, "exact", f"matched '{alt}'")
        hedge_ok = " or " in f" {g} "                    # the gold answer itself says "or"
        why = ""
        for m in re.finditer(rf"(?<![\w.]){re.escape(g)}(?![\w])", a):
            if _negated(a[:m.start()]):
                why = f"'{alt}' appears only negated"
                continue
            if not hedge_ok and _hedged(a, m.start(), m.end()):
                why = f"'{alt}' appears only as one of several options"
                continue
            return ScoreResult(True, 1.0, "exact", f"matched '{alt}'")
        if why:
            return ScoreResult(False, 0.0, "exact", why)
    return ScoreResult(False, 0.0, "exact", f"none of {alternatives(expected)} found")


# ------------------------------------------------------------------- numeric
def parse_numbers(text: str) -> list[float]:
    """Every number in the text ($, commas, %, signs and small number words handled)."""
    t = strip_accents(str(text)).lower()
    for w, v in NUM_WORDS.items():
        t = re.sub(rf"\b{w}\b", str(v), t)
    out = []
    for m in NUM_RE.finditer(t):
        tok = m.group(0).replace("$", "").replace(",", "")
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def numeric_match(answer: str, expected: str, cfg: Optional[Config] = None) -> ScoreResult:
    """The answer's final (or leading) number equals an expected number within the configured tolerance."""
    sc = (cfg or CONFIG).scoring
    exp = parse_numbers(alternatives(expected)[0])
    if not exp:
        raise ValueError(f"expected answer {expected!r} has no number")
    target = exp[0]
    t = strip_accents(str(answer)).lower()
    hedge = re.search(r"\bbetween\s+(\$?\d[\d,]*(?:\.\d+)?)\s+(?:and|to)\s+(\$?\d[\d,]*(?:\.\d+)?)", t) or \
        re.search(r"(?<![\w.])(\$?\d[\d,]*(?:\.\d+)?)\s*(?:%|[a-z]+)?\s*(?:\bor\b|–|—)\s*(\$?\d[\d,]*(?:\.\d+)?)", t)
    if hedge:
        lo, hi = (parse_numbers(hedge.group(i)) for i in (1, 2))
        if lo and hi and lo[0] != hi[0]:
            return ScoreResult(False, 0.0, "numeric", f"hedged between {lo[0]:g} and {hi[0]:g}")
    # a negated number ("not 45", "isn't $30") is not the answer
    t = re.sub(r"\b(?:not|never|no longer|isn't|isn’t|is not|wasn't|was not)\s+(?:about\s+|around\s+|exactly\s+)?"
               r"-?\$?\d[\d,]*(?:\.\d+)?", " ", t)
    nums = parse_numbers(t)
    if not nums:
        return ScoreResult(False, 0.0, "numeric", "no number in the answer")

    def close(x: float) -> bool:
        return abs(x - target) <= max(sc.numeric_abs_tol, sc.numeric_rel_tol * abs(target))

    for which, x in (("final", nums[-1]), ("leading", nums[0])):
        if close(x):
            return ScoreResult(True, 1.0, "numeric", f"{which} number {x:g} ≈ {target:g}")
    return ScoreResult(False, 0.0, "numeric", f"final number {nums[-1]:g} ≠ {target:g}")


# ----------------------------------------------------------------- free text
def _toks(s: str) -> set:
    return {w[:6] for w in re.findall(r"[a-z0-9]+", normalize(s)) if w not in STOP and len(w) > 1}


def keypoint_coverage(answer: str, reference: str, cfg: Optional[Config] = None) -> ScoreResult:
    """Offline fallback: share of reference key points (";"-separated) whose content words mostly appear."""
    pts = [p for p in reference.split(";") if p.strip()]
    at = _toks(answer)
    hits = [p for p in pts if _toks(p) and len(_toks(p) & at) >= max(1, (len(_toks(p)) + 1) // 2)]
    score = len(hits) / len(pts) if pts else 0.0
    return ScoreResult(score >= (cfg or CONFIG).scoring.keypoint_pass, round(score, 3), "keypoint_fallback",
                       f"{len(hits)}/{len(pts)} key points covered")


def llm_judge(query: str, answer: str, reference: str, cfg: Optional[Config] = None) -> ScoreResult:
    """Score a free-text answer 0-1 against the reference key points with the judge model (key-point fallback)."""
    from components.base import parse_json
    from components.prompts import JUDGE_SYSTEM, judge_user
    from components.providers import ProviderError, get_provider

    cfg = cfg or CONFIG
    spec = cfg.judge
    try:
        r = get_provider(spec, cfg).complete(spec, JUDGE_SYSTEM, judge_user(query, reference, answer))
    except ProviderError as e:
        fb = keypoint_coverage(answer, reference, cfg)
        fb.detail = f"judge unavailable ({str(e)[:80]}); {fb.detail}"
        return fb
    data = parse_json(r.text)
    try:
        score = max(0.0, min(1.0, float(data["score"])))
    except (KeyError, TypeError, ValueError):
        fb = keypoint_coverage(answer, reference, cfg)
        fb.detail = f"judge returned unusable JSON; {fb.detail}"
        fb.judge_cost_usd = r.cost_usd
        return fb
    return ScoreResult(score >= cfg.scoring.judge_pass, round(score, 3), "llm_judge",
                       str(data.get("reason", ""))[:200], r.cost_usd, r.latency_ms)


# ----------------------------------------------------------------- dispatch
def score_answer(answer: str, expected: str, answer_type: str = "exact", query: str = "", judge: bool = True,
                 cfg: Optional[Config] = None) -> ScoreResult:
    """Score one answer by type: exact, numeric, or free_text (LLM judge, else key-point coverage)."""
    if answer_type not in ANSWER_TYPES:
        raise ValueError(f"unknown answer_type {answer_type!r}")
    if not str(answer).strip() or is_abstention(answer):
        return ScoreResult(False, 0.0, "abstention", "empty or 'I don't know' answer")
    if answer_type == "exact":
        return exact_match(answer, expected)
    if answer_type == "numeric":
        return numeric_match(answer, expected, cfg)
    return llm_judge(query, answer, expected, cfg) if judge else keypoint_coverage(answer, expected, cfg)


def score_item(item: dict, answer: str, judge: bool = True, cfg: Optional[Config] = None) -> ScoreResult:
    """Score an answer for one eval/dataset.json item."""
    return score_answer(answer, item["expected_answer"], item["answer_type"], item.get("query", ""), judge, cfg)


def is_correct(answer: str, gold: str, aliases: Optional[Iterable[str]] = None, answer_type: Optional[str] = None) -> bool:
    """Backwards-compatible boolean check (no LLM calls). Numeric gold answers use numeric matching."""
    expected = " | ".join([gold, *(aliases or [])])
    if answer_type is None:
        answer_type = "numeric" if re.fullmatch(r"\s*-?\$?[\d,]+(\.\d+)?\s*%?\s*", str(gold)) else "exact"
    return score_answer(answer, expected, answer_type, judge=False).correct
