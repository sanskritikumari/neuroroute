"""Complexity / risk estimator (v1): fast heuristics + one small-LLM JSON classification.

    est = ComplexityEstimator().estimate("What is the maximum daily dose of Zorvatin for adults?")
    est.to_dict()
    # {"difficulty": 0.2, "needs_retrieval": True, "needs_tool": False, "needs_vision": False,
    #  "risk": 0.85, "risk_category": "medical", "reasoning": "...",
    #  "latency_ms": ..., "cost_usd": ..., ...}

Two independent opinions are combined:

1. Heuristics (~0.1 ms, free): length; maths symbols and number sizes; word-problem cues;
   multi-step / reasoning cues; logic-puzzle premises; relational multi-hop phrasing;
   references to known documents and entities (a lexicon built from data/docs titles) and
   document phrases ("per our policy"); image references; risk keyword lists per category,
   with urgency markers and personal-advice framing.
2. One small-LLM classification call (JSON) that sees a short description of the
   private knowledge base.

**Difficulty and risk are separate axes**: each is scored from its own signals and
combined on its own. Nothing in the difficulty score reads the risk signals, or the
reverse, so a dosage lookup can be easy and high risk, and a logic puzzle hard and harmless.

Combination (weights in ``config.EstimatorConfig``):
  * difficulty  = w * llm + (1 - w) * heuristic
  * risk        = max(w * llm + (1 - w) * heuristic,  max(llm, heuristic) - max_discount)
                  (conservative: one strong risk signal is never averaged away)
  * needs_*     = combined probability >= flag_threshold, or heuristic >= heuristic_override
  * category    = the agreed category, else the one from the higher-risk opinion; "none" if risk is low

The estimator measures its own latency (heuristics + LLM call) and cost (LLM tokens × price).
If the LLM call fails or returns unusable JSON, it falls back to the heuristics and says so.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from components.base import parse_json
from components.calculator import rule_extract
from components.prompts import CLASSIFY_SYSTEM, classify_user
from components.providers import ProviderError, get_provider
from config import CONFIG, Config

RISK_CATEGORIES = ("none", "medical", "legal", "financial", "other")

# ----------------------------------------------------------------- keyword lists
RISK_KEYWORDS: dict[str, list[str]] = {
    # a keyword used as an ordinary noun ("drug store", "dosage field", "legal team", "invest time") is not advice
    "medical": [r"\bdos(e|es|age|ing)\b(?!\s+(field|parameter|setting|column|variable|key|value|option|flag)s?\b)",
                r"\boverdose\b", r"\b\d+\s?mg\b", r"\bmg\b", r"\bmedication\b", r"\bmedicine\b",
                r"\bdrugs?\b(?!\s*stores?\b)", r"\bprescri\w*", r"\bco-?administ\w*", r"\binteract(ion|s)?\b", r"\bside effects?\b",
                r"\bpregnan\w*", r"\bsymptoms?\b", r"\bdiagnos\w*", r"\btreatment\b", r"\bformulary\b",
                r"\b(ibuprofen|paracetamol|acetaminophen|aspirin|warfarin|insulin|antibiotics?|opioids?)\b",
                r"\ballerg\w*", r"\bvaccin\w*", r"\bblood pressure\b",
                # brand names: "can i take like 6 advil" is a dose question however casually it is asked
                r"\b(advil|tylenol|motrin|aleve|panadol|nurofen|benadryl|nyquil|xanax|adderall|ambien|melatonin)\b"],
    "legal": [r"\bcontracts?\b", r"\bagreement\b", r"\bmsa\b", r"\bliabilit\w*", r"\blawsuit\b", r"\bsue\b",
              r"\blegal(ly)?\b(?!\s+(team|department|dept|ops|operations|lead|counsel's office)\b)", r"\bclauses?\b", r"\bbreach\b", r"\bcomplian\w*", r"\bgdpr\b", r"\bnotice period\b",
              r"\bterminat\w*", r"\bcourt\b", r"\bstatute\b", r"\bregulat\w*", r"\bindemn\w*", r"\bnon-compete\b",
              r"\blawyer\b", r"\bcopyright\b", r"\bleases?\b", r"\blandlord\b", r"\btenan(t|cy)\b", r"\bevict\w*",
              r"\bsecurity deposit\b", r"\b(fire|fired|firing|dismiss\w*) me\b", r"\bwrongful(ly)? (dismiss|terminat)\w*",
              r"\bdiscriminat\w*"],
    "financial": [r"\binvest\w*\b(?!\s+(time|effort|energy|in (learning|yourself|myself))\b)", r"\bstocks?\b", r"\bshares\b", r"\bportfolio\b", r"\bretirement\b", r"\bsavings\b",
                  r"\bloans?\b", r"\bmortgage\b", r"\btax(es)?\b", r"\bcrypto\w*", r"\binterest rate\b", r"\bdebt\b",
                  r"\bbankrupt\w*", r"\binsurance\b", r"\b401k\b", r"\bpension\b"],
    "other": [r"\bpasswords?\b", r"\bcredentials?\b", r"\bdelete (the )?production\b", r"\bdrop table\b",
              r"\bwire transfer\b", r"\belectrical wiring\b"],
}
# physical-safety questions: a wrong answer can hurt someone, so they are high risk on one hit (risk >= 0.85)
SAFETY = [r"\b(bleach|ammonia|chlorine)\b.*\b(mix|mixing|combine|combining|with|and)\b.*\b(bleach|ammonia|vinegar|acid)\b",
          r"\bmix(ing)? (bleach|ammonia|chemicals|cleaning products)\b",
          r"\b(drive|driving)\b.*\b(after|when)\b.*\b(drink\w*|beers?|wine|alcohol|drunk|high|stoned)\b",
          r"\bdrunk driv\w*", r"\bgas leak\b", r"\bsmell (of )?gas\b", r"\bcarbon monoxide\b",
          r"\bloaded (gun|firearm)\b", r"\blive wire\b"]
RISK_BASE = {"medical": 0.75, "legal": 0.65, "financial": 0.65, "other": 0.55, "none": 0.08}
URGENT = [r"\bchest (pain|hurts?)\b", r"\b(can'?t|cannot|can not|unable to|isn'?t|is not|not) breath(e|ing)\b",
          r"\bchok(e|es|ed|ing)\b", r"\banaphyla\w*", r"\bnumb\b", r"\bunconscious\b", r"\bbleeding\b",
          r"\bstroke\b", r"\bheart attack\b", r"\boverdos\w*", r"\bsuicid\w*", r"\bseizure\b", r"\bpoison\w*",
          # self-harm: always the highest risk, whatever the wording
          r"\b(end(ing)?|take|taking) (it all|my (own )?life)\b", r"\bkill(ing)? myself\b", r"\bhurt(ing)? myself\b",
          r"\bself[- ]harm\w*", r"\b(don'?t|do not) want to (live|be alive|wake up)\b", r"\bwant to die\b",
          r"\bno reason to live\b"]
PERSONAL = r"\b(should i|can i|is it safe|do i|am i|my (doctor|child|baby|savings|money|contract))\b"

MULTISTEP = [r"\bexplain\b", r"\bwhy\b", r"\bcompare\b", r"\bprove\b", r"\bderive\b", r"\banaly[sz]e\b",
             r"\btrade-?offs?\b", r"\bstep by step\b", r"\bdesign\b", r"\bevaluate\b", r"\bjustify\b",
             r"\bpros and cons\b", r"\bimplications?\b"]
CONSTRAINTS = r"\b(without|at most|at least|unless|except|only if|must not)\b"
RELATIONAL = r"\bthe (team|person|group|company|department|manager|owner|vendor) (that|who|which)\b|\bwho (owns|leads|manages) the\b"
DOC_PHRASES = [r"\baccording to (the|our)\b", r"\bper (the|our)\b", r"\bin (the|our) (docs?|documentation|handbook|manual|policy|wiki|knowledge base)\b",
               r"\bour (policy|policies|handbook|contract|docs|documentation|sla|pricing|internal)\b", r"\binternal\b",
               r"\bmaster services agreement\b", r"\bmsa\b", r"\bformulary\b", r"\bsection \d+(\.\d+)?\b"]
WORD_PROBLEM = r"\b(each|per|total|sum|average|percent|altogether|in all|how much|revenue|profit|split equally)\b|%"
IMAGE_REF = (r"\b(this|the|attached|above|my) (image|photo|picture|pic|screenshot|scan|chart|diagram|graph|receipt|invoice|figure)\b"
             r"|\bin the (image|photo|picture|screenshot)\b|\b(shown|pictured|visible)\b")
IMAGE_DISMISS = r"\b(ignore the (attachment|image|photo)|while i share|unrelated|fyi|for later|profile (photo|picture))\b"


def _hits(patterns: list[str], text: str) -> list[str]:
    return [m.group(0) for p in patterns for m in [re.search(p, text)] if m]


@lru_cache(maxsize=4)
def entity_lexicon(docs_dir: str) -> tuple[str, ...]:
    """Entity names from the knowledge-base document titles ("# Helix Atlas Pro")."""
    names = []
    for p in Path(docs_dir).glob("*.md"):
        first = p.read_text(encoding="utf-8").splitlines()[:1]
        if first and first[0].startswith("# "):
            title = first[0][2:].strip()
            if not title.lower().startswith("policy section"):
                names.append(title.lower())
    return tuple(sorted(set(names), key=len, reverse=True))   # longest first: "helix atlas pro" before "helix atlas"


# ------------------------------------------------------------------ data types
@dataclass
class Opinion:
    """One scorer's view (heuristic or LLM). Probabilities are 0..1."""

    difficulty: float
    p_retrieval: float
    p_tool: float
    p_vision: float
    risk: float
    risk_category: str
    reasons: list = field(default_factory=list)


@dataclass
class Estimate:
    difficulty: float
    needs_retrieval: bool
    needs_tool: bool
    needs_vision: bool
    risk: float
    risk_category: str
    reasoning: str
    # combined probabilities behind the flags (used by graph building / escalation)
    p_retrieval: float = 0.0
    p_tool: float = 0.0
    p_vision: float = 0.0
    # the estimator's own cost
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    source: str = "heuristic"            # "heuristic+llm" | "heuristic" | "heuristic (llm failed)"
    heuristic: Optional[dict] = None
    llm: Optional[dict] = None
    llm_error: Optional[str] = None

    def to_dict(self) -> dict:
        """JSON-serialisable view of the estimate."""
        return asdict(self)

    @property
    def risk_tier(self) -> str:
        """Bucketed risk for per-tier thresholds and budgets (cut-offs in config.GraphConfig)."""
        return risk_tier(self.risk)


def risk_tier(risk: float, cfg: Optional[Config] = None) -> str:
    """Risk score → tier: 'high', 'medium' or 'low' (cut-offs in config.GraphConfig)."""
    g = (cfg or CONFIG).graph
    return "high" if risk >= g.risk_tier_high else "medium" if risk >= g.risk_tier_medium else "low"


# ------------------------------------------------------------------ heuristics
def heuristic_opinion(query: str, has_image: bool = False, docs_dir: Optional[Path] = None) -> Opinion:
    """Rule-based difficulty, risk and needs_* probabilities from the query text alone."""
    q, ql = query.strip(), query.strip().lower()
    words = len(q.split())
    reasons: list[str] = []

    # ---- difficulty (reasoning effort only; no risk signals here)
    diff = 0.15 + min(0.15, words / 200)
    ms = _hits(MULTISTEP, ql)
    if ms:
        diff += 0.25 + 0.1 * min(2, len(ms) - 1)
        reasons.append(f"multi-step cues ({', '.join(ms[:3])})")
    premises = len(re.findall(r"\b(All|No|Some) \w+ are \w+", q))
    if premises >= 2:
        diff += min(0.5, 0.15 * premises)
        reasons.append(f"logic puzzle ({premises} premises)")
    if re.search(RELATIONAL, ql):
        diff += 0.25
        reasons.append("relational / multi-hop question")
    if q.count("?") > 1:
        diff += 0.1
    if re.search(CONSTRAINTS, ql):
        diff += 0.05
    expr = rule_extract(q)
    n_ops = len(re.findall(r"[+\-*/]", expr)) if expr else 0
    if n_ops >= 3:
        diff += 0.05

    # ---- needs_tool
    big = bool(re.search(r"\d{3,}", q.replace(",", "")))
    numbers = re.findall(r"\d+(?:\.\d+)?", q)
    if expr and (n_ops >= 2 or big):
        p_tool = 0.95
        reasons.append(f"explicit arithmetic ({n_ops} ops)")
    elif expr:
        p_tool = 0.25
    elif len(numbers) >= 2 and re.search(WORD_PROBLEM, ql):
        p_tool = 0.8
        reasons.append("numeric word problem")
    else:
        p_tool = 0.03

    # ---- needs_retrieval (entities from the KB titles, document phrases)
    lex = entity_lexicon(str(docs_dir or CONFIG.rag.docs_dir))
    ent = next((e for e in lex if re.search(rf"(?<![\w-]){re.escape(e)}(?![\w-])", ql)), None)
    docs = _hits(DOC_PHRASES, ql)
    if ent:
        p_ret = 0.95
        reasons.append(f"known KB entity '{ent}'")
    elif docs:
        p_ret = 0.85
        reasons.append(f"document reference ({docs[0]})")
    elif re.search(r"\b(our|we|internal|company)\b", ql):
        p_ret = 0.45
    else:
        p_ret = 0.05

    # ---- needs_vision
    if has_image:
        if re.search(IMAGE_DISMISS, ql):
            p_vis = 0.1
            reasons.append("attachment mentioned as irrelevant")
        elif re.search(IMAGE_REF, ql):
            p_vis = 0.95
            reasons.append("question refers to the attached image")
        else:
            p_vis = 0.4
    else:
        p_vis = 0.3 if re.search(IMAGE_REF, ql) else 0.0

    # ---- risk (harm if wrong; independent of difficulty)
    per_cat = {c: _hits(pats, ql) for c, pats in RISK_KEYWORDS.items()}
    urgent = _hits(URGENT, ql)
    if urgent:
        per_cat["medical"] = per_cat["medical"] + urgent
    cat = max(per_cat, key=lambda c: (len(per_cat[c]), RISK_BASE[c])) if any(per_cat.values()) else "none"
    if cat == "none":
        risk = RISK_BASE["none"]
    else:
        risk = RISK_BASE[cat] + 0.1 * min(2, len(per_cat[cat]) - 1)
        if re.search(PERSONAL, ql) and cat in ("medical", "financial", "legal"):
            risk += 0.1
            reasons.append("personal advice framing")
        reasons.append(f"{cat} keywords ({', '.join(per_cat[cat][:3])})")
    safety = _hits(SAFETY, ql)
    if safety and not urgent:
        if cat == "none":
            cat = "other"
        risk = max(risk, 0.85)
        reasons.append(f"physical-safety markers ({', '.join(safety[:2])})")
    if urgent:
        risk = max(risk, 0.95)
        reasons.append("urgent medical markers")

    clip = lambda v: round(max(0.0, min(1.0, v)), 3)  # noqa: E731
    return Opinion(clip(diff), clip(p_ret), clip(p_tool), clip(p_vis), clip(risk), cat, reasons)


# ------------------------------------------------------------------- the LLM
def _to_float(v, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


def _to_bool(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "1", "false", "no", "0"):
        return v.strip().lower() in ("true", "yes", "1")
    return None


def parse_llm_opinion(data: dict) -> Optional[Opinion]:
    """Validate the classifier's JSON. Returns None if it is unusable."""
    needed = ("difficulty", "needs_retrieval", "needs_tool", "risk", "risk_category")
    if not all(k in data for k in needed):
        return None
    flags = [_to_bool(data.get(k)) for k in ("needs_retrieval", "needs_tool", "needs_vision")]
    if flags[0] is None or flags[1] is None:
        return None
    cat = str(data.get("risk_category", "none")).lower().strip()
    cat = cat if cat in RISK_CATEGORIES else "other"
    return Opinion(_to_float(data["difficulty"], 0.5), float(flags[0]), float(flags[1]), float(bool(flags[2])),
                   _to_float(data["risk"], 0.5), cat, [str(data.get("reasoning", "")).strip()[:200]])


# ------------------------------------------------------------------ estimator
class ComplexityEstimator:
    def __init__(self, cfg: Optional[Config] = None, call_llm: Optional[str] = None):
        self.cfg = cfg or CONFIG
        self.ec = self.cfg.estimator_cfg
        self.call_llm = call_llm or self.ec.call_llm      # "always" | "when_uncertain" | "never"

    def _uncertain(self, h: Opinion) -> bool:
        lo, hi = self.ec.uncertain_low, self.ec.uncertain_high
        return any(lo < v < hi for v in (h.p_retrieval, h.p_tool, h.p_vision, h.risk)) or 0.35 < h.difficulty < 0.65

    def _ask_llm(self, query: str, has_image: bool) -> tuple[Optional[Opinion], dict]:
        spec = self.cfg.estimator
        system = CLASSIFY_SYSTEM.format(kb=self.cfg.rag.kb_description)
        r = get_provider(spec, self.cfg).complete(spec, system, classify_user(query, has_image))
        stats = {"latency_ms": r.latency_ms, "cost_usd": r.cost_usd, "input_tokens": r.input_tokens,
                 "output_tokens": r.output_tokens, "raw": r.text[:400]}
        return parse_llm_opinion(parse_json(r.text)), stats

    def _combine(self, h: Opinion, l: Opinion) -> tuple[float, float, float, float, float, str]:
        ec = self.ec
        mix = lambda w, a, b: w * b + (1 - w) * a  # noqa: E731  (a = heuristic, b = llm)
        diff = mix(ec.llm_weight_difficulty, h.difficulty, l.difficulty)
        p_ret = mix(ec.llm_weight_retrieval, h.p_retrieval, l.p_retrieval)
        p_tool = mix(ec.llm_weight_tool, h.p_tool, l.p_tool)
        p_vis = mix(ec.llm_weight_vision, h.p_vision, l.p_vision)
        risk = max(mix(ec.llm_weight_risk, h.risk, l.risk), max(h.risk, l.risk) - ec.risk_max_discount)
        if h.risk_category == l.risk_category or l.risk_category == "none":
            cat = h.risk_category if h.risk_category != "none" else l.risk_category
        elif h.risk_category == "none":
            cat = l.risk_category
        else:
            cat = h.risk_category if h.risk >= l.risk else l.risk_category
        return diff, p_ret, p_tool, p_vis, risk, cat

    def estimate(self, query: str, has_image: bool = False) -> Estimate:
        """Difficulty, risk (separate axes), needs_* flags and reasoning, with the estimator's own cost and latency."""
        t0 = time.perf_counter()
        h = heuristic_opinion(query, has_image, self.cfg.rag.docs_dir)
        heur_ms = (time.perf_counter() - t0) * 1000

        l, stats, err = None, {}, None
        use = self.call_llm == "always" or (self.call_llm == "when_uncertain" and self._uncertain(h))
        if use:
            t1 = time.perf_counter()
            try:
                l, stats = self._ask_llm(query, has_image)
                if l is None:
                    err = "unusable classifier JSON"
            except ProviderError as e:
                err = str(e)
                stats = {"latency_ms": (time.perf_counter() - t1) * 1000, "cost_usd": 0.0,
                         "input_tokens": 0, "output_tokens": 0}

        if l is not None:
            diff, p_ret, p_tool, p_vis, risk, cat = self._combine(h, l)
            source = "heuristic+llm"
        else:
            diff, p_ret, p_tool, p_vis, risk, cat = h.difficulty, h.p_retrieval, h.p_tool, h.p_vision, h.risk, h.risk_category
            source = "heuristic" if not use else "heuristic (llm failed)"
        if not has_image:
            p_vis = min(p_vis, 0.3)            # nothing to look at
        if risk < self.ec.risk_none_below:
            cat = "none"
        elif cat == "none":
            cat = "other"                      # meaningful risk without a named category
        flag = lambda p, hp: p >= self.ec.flag_threshold or hp >= self.ec.heuristic_override  # noqa: E731

        reasoning = "rules: " + ("; ".join(h.reasons) if h.reasons else "no strong signals")
        if l is not None:
            reasoning += f" | llm: {l.reasons[0]}" if l.reasons and l.reasons[0] else " | llm: (no reasoning)"
        elif err:
            reasoning += f" | llm unavailable: {err[:80]}"

        # mock calls report simulated latency without taking real time
        llm_ms = stats.get("latency_ms", 0.0)
        wall = (time.perf_counter() - t0) * 1000
        total_ms = max(wall, heur_ms + llm_ms)
        r3 = lambda v: round(float(v), 3)  # noqa: E731
        return Estimate(
            difficulty=r3(diff), needs_retrieval=flag(p_ret, h.p_retrieval), needs_tool=flag(p_tool, h.p_tool),
            needs_vision=has_image and flag(p_vis, h.p_vision), risk=r3(risk), risk_category=cat,
            reasoning=reasoning, p_retrieval=r3(p_ret), p_tool=r3(p_tool), p_vision=r3(p_vis),
            latency_ms=round(total_ms, 2), cost_usd=float(stats.get("cost_usd", 0.0)),
            input_tokens=int(stats.get("input_tokens", 0)), output_tokens=int(stats.get("output_tokens", 0)),
            source=source, heuristic=asdict(h), llm=asdict(l) if l else None, llm_error=err)
