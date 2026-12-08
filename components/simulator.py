"""Deterministic model simulator for LLM_PROVIDER=mock (parameters: config.MockConfig).

For a question with a reference answer (eval/dataset.json, eval/synthetic_dataset.json, the demo queries) each model
"knows" the answer with a probability set by its skill, the question's tier, and what is in its context:

    general question     p = skill[role] + tier_shift[tier]
    private-docs         p = grounded[role] if the answer is in the context (retrieved chunks, OCR), else no_docs
    math                 p = calc_given if a matching calculator result is in the context, else math_no_tool[role]

The draw u = hash(role, question) is fixed, so the same model always gives the same answer to the same question,
and more context can only turn a wrong answer right. A correct answer is the reference; a wrong one is plausible
(a nearby number, the other yes/no, another entity) or an abstention. Self-reported confidence and log-probs are
high when right; when wrong the small model stays over-confident while the large one is more cautious.
Self-consistency samples (temperature > 0) redraw per sample, so uncertain questions disagree.

The verifier knows whether a proposed answer is right with probability skill["verifier"] (higher with evidence).
Everything here is a simulation: it says nothing about real model quality, and the app labels it SIMULATED.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from typing import Optional

from config import ROOT, Config, MockConfig

SIMULATOR_VERSION = 2          # bump when behaviour changes: invalidates cached mock calls and benchmark results
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def h(*parts: object) -> float:
    """Deterministic uniform [0, 1) from any values."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2**32


def norm(q: str) -> str:
    """Normalised question text used to look up reference answers."""
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip(" ?.!")


# demo questions retired from the landing page, with the reference they were simulated with
LEGACY_DEMO = [
    ("What is the capital of Kenya?", "Nairobi", "exact", {"tier": "easy", "docs": False, "math": False}),
    ("What is the refund window for Helix Atlas Pro?", "45 days|45", "exact",
     {"tier": "moderate", "docs": True, "math": False}),
]


# ----------------------------------------------------------------- reference answers
@lru_cache(maxsize=1)
def references() -> dict:
    """normalised question -> {gold: [alternatives], type, tier, docs, math}"""
    refs: dict = {}

    def kind_of(gold: str) -> str:
        return "numeric" if _NUM.fullmatch(gold.split("|")[0].strip().replace("$", "")) else "exact"

    try:
        for it in json.loads((ROOT / "eval" / "synthetic_dataset.json").read_text(encoding="utf-8")):
            tier = "high_risk" if it.get("risk") in ("high", "medium") else "easy" if it.get("difficulty", 0.5) < 0.3 \
                else "moderate"
            refs[norm(it["question"])] = {"gold": [it["gold"], *it.get("aliases", [])], "type": kind_of(it["gold"]),
                                          "tier": tier, "docs": bool(it.get("needs_retrieval")),
                                          "math": bool(it.get("needs_tool"))}
    except (OSError, ValueError, KeyError):
        pass
    try:
        for it in json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8")):
            t = it["answer_type"]
            refs[norm(it["query"])] = {"gold": it["expected_answer"].split("|"), "type": t, "tier": it["tier"],
                                       "docs": bool(it["needs_docs"]),
                                       "math": t == "numeric" and not it["needs_docs"] and it["tier"] == "moderate"}
    except (OSError, ValueError, KeyError):
        pass
    try:
        from ui.view import ALL_EXAMPLES

        # questions that were demo cards before the landing page (tests and docs still use them): simulated exactly
        # as they were then
        for q, gold, kind, sim in LEGACY_DEMO:
            refs[norm(q)] = {"gold": gold.split("|"), "type": kind, **sim}
        for ex in ALL_EXAMPLES:
            if "sim" in ex:                       # pinned: the card's simulated behaviour never depends on its label
                refs[norm(ex["query"])] = {"gold": ex["expected"].split("|"), "type": ex["type"], **ex["sim"]}
                continue
            if norm(ex["query"]) in refs:         # already a dataset question: simulate it as the dataset says
                continue
            refs[norm(ex["query"])] = {"gold": ex["expected"].split("|"), "type": ex["type"],
                                       "tier": "high_risk" if "high risk" in ex["label"] or "logic" in ex["label"]
                                       else "easy" if ex["label"].endswith(("fact",)) else "moderate",
                                       "docs": "docs" in ex["label"] or "Medical" in ex["label"] or bool(ex.get("image")),
                                       "math": ex["label"].endswith("Word problem")}
    except Exception:  # noqa: BLE001 - the demo list is optional
        pass
    # public benchmark subsets (eval/public/*.jsonl): tagged with their source, so their answers never become the
    # wrong answers drawn for the own dataset's questions (and the reverse)
    for f in sorted((ROOT / "eval" / "public").glob("*.jsonl")):
        try:
            for ln in f.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                it = json.loads(ln)
                t = it["answer_type"]
                refs.setdefault(norm(it["query"]), {
                    "gold": it["expected_answer"].split("|"), "type": t, "tier": it["tier"], "docs": False,
                    "math": it.get("source") == "gsm8k", "source": it.get("source", f.stem)})
        except (OSError, ValueError, KeyError):
            continue
    return refs


@lru_cache(maxsize=1)
def references_hash() -> str:
    """Short content hash of the reference pool. Wrong answers are drawn from it, so cached simulated results must be
    invalidated when it changes (a new question, a changed demo example)."""
    import hashlib

    blob = json.dumps(references(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def fingerprint(cfg: Config) -> list:
    """Everything a simulated reply depends on besides the call itself: version, parameters, noise, reference pool.
    Used in the LLM cache key and the benchmark cache fingerprint."""
    from dataclasses import asdict

    return [SIMULATOR_VERSION, asdict(cfg.mock), cfg.mock_noise, references_hash()]


def reference(question: str) -> Optional[dict]:
    """The reference answer record for a question ({gold, type, tier, docs, math}), or None."""
    return references().get(norm(question))


# ----------------------------------------------------------------- answers
def _nums(s: str) -> list[float]:
    out = []
    for m in _NUM.findall(s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def in_context(ref: dict, ctx: str) -> bool:
    """Is the reference answer present in the context (retrieved chunks / OCR text)?"""
    c = ctx.lower()
    for g in ref["gold"]:
        g = g.strip()
        if ref["type"] == "free_text":
            pts = [p for p in g.split(";") if p.strip()]
            words = {w for p in pts for w in re.findall(r"[a-z]{4,}", p.lower())}
            if words and sum(w in c for w in words) >= 0.6 * len(words):
                return True
        elif ref["type"] == "numeric":
            gv = _nums(g)
            if gv and any(abs(v - gv[0]) <= 1e-6 + 0.0005 * abs(gv[0]) for v in _nums(c)):
                return True
        elif g and re.search(rf"(?<!\w){re.escape(g.lower())}(?!\w)", c):
            return True
    return False


def calc_matches(ref: dict, ctx: str) -> bool:
    """True when the context has a calculator result equal to the reference answer."""
    m = re.search(r"\[calculator\][^=]*=\s*(-?[\d.,]+)", ctx)
    gv = _nums(ref["gold"][0])
    return bool(m and gv and _nums(m.group(1)) and abs(_nums(m.group(1))[0] - gv[0]) <= 1e-6 + 0.0005 * abs(gv[0]))


def p_correct(role: str, ref: dict, ctx: str, mc: MockConfig) -> float:
    """Probability that ``role`` answers correctly given the reference and the context (see the module docstring)."""
    r = role if role in mc.grounded else "large" if role == "verifier" else "small"
    if ref["docs"]:
        p = mc.grounded[r] if in_context(ref, ctx) else mc.no_docs
    elif ref["math"]:
        p = mc.calc_given if calc_matches(ref, ctx) else mc.math_no_tool[r]
    else:
        p = mc.skill[r] + mc.tier_shift.get(ref["tier"], 0.0)
    return max(0.0, min(mc.max_p, p))


def canonical(ref: dict) -> str:
    """The answer a correct model gives: the first reference alternative (key points joined for free text)."""
    g = ref["gold"][0].strip()
    if ref["type"] == "free_text":
        pts = [p.strip() for p in g.split(";") if p.strip()]
        return (pts[0][0].upper() + pts[0][1:] + ("; " + "; ".join(pts[1:]) if len(pts) > 1 else "") + ".") if pts else g
    return g


def wrong_answer(ref: dict, role: str, question: str, seed: Optional[int]) -> str:
    """A plausible wrong answer: a nearby number, the other yes/no, or another answer of the same type."""
    g = ref["gold"][0].strip()
    u = h("wrong", role, question, seed)
    if re.match(r"(?i)^(yes|no)\b", g):
        return ("No" if g.lower().startswith("yes") else "Yes") + g[3 if g.lower().startswith("yes") else 2:]
    m = _NUM.search(g)
    if m and ref["type"] != "free_text":
        v = float(m.group().replace(",", ""))
        factor = [1.1, 0.9, 1.5, 0.5, 1.25, 0.8][int(u * 6)]
        w = v * factor if v else 7.0
        txt = f"{w:.2f}" if ("." in m.group() and not float(w).is_integer()) else f"{round(w):,}" if "," in m.group() \
            else str(round(w)) if abs(w - round(w)) < 0.05 or "." not in m.group() else f"{w:.2f}"
        if txt.replace(",", "") == m.group().replace(",", ""):
            txt = str(round(v) + 7)
        return g[:m.start()] + txt + g[m.end():]
    pool = [canonical(r) for r in references().values()
            if r["type"] == ref["type"] and r["gold"][0] != g and r.get("source") == ref.get("source")]
    return pool[int(u * len(pool))] if pool else f"Not {g}"


def is_abstention(ans: str) -> bool:
    """True when the answer declines to answer."""
    return bool(re.match(r"(?i)\s*(i don'?t know|unknown|i'm not sure)", ans))


def simulate_answer(role: str, question: str, ctx: str, mc: MockConfig, sample: Optional[int] = None
                    ) -> Optional[tuple[str, float, float]]:
    """(answer, self-reported confidence, mean token probability), or None for a question with no reference."""
    ref = reference(question)
    if ref is None:
        return None
    r = role if role in mc.grounded else "small"
    p = p_correct(role, ref, ctx, mc)
    u = h("draw", role, norm(question)) if sample is None else h("sample", role, norm(question), sample)
    v = h("style", role, norm(question), sample)
    if u < p:
        lo, hi = mc.conf_correct
        return canonical(ref), round(lo + (hi - lo) * v, 3), round(0.86 + 0.12 * v, 4)
    if h("abstain", role, norm(question), sample) < mc.abstain_when_wrong.get(r, 0.3):
        return "I don't know", round(0.15 + 0.2 * v, 3), round(0.7 + 0.1 * v, 4)
    lo, hi = mc.conf_wrong.get(r, (0.5, 0.85))
    return wrong_answer(ref, r, norm(question), sample), round(lo + (hi - lo) * v, 3), round(0.6 + 0.3 * v, 4)


def simulate_verdict(question: str, proposed: str, ctx: str, mc: MockConfig) -> Optional[dict]:
    """Verifier on a question with a reference: right about the proposed answer with probability skill['verifier']
    (+0.06 with evidence in the context)."""
    ref = reference(question)
    if ref is None:
        return None
    from eval.scoring import is_correct

    truly = (not is_abstention(proposed)) and is_correct(proposed, ref["gold"][0], ref["gold"][1:], ref["type"])
    p_right = min(mc.max_p, mc.skill["verifier"] + (0.06 if in_context(ref, ctx) else 0.0))
    v = h("vscore", norm(question), proposed)
    if h("verify", norm(question), proposed) < p_right:
        says = truly
        score = 0.82 + 0.15 * v if says else 0.05 + 0.2 * v
    else:
        says = not truly
        score = 0.55 + 0.2 * v if says else 0.3 + 0.15 * v
    if is_abstention(proposed):
        return {"verdict": "incorrect", "score": round(0.08 + 0.1 * v, 3), "reason": "the answer declines to answer"}
    return {"verdict": "correct" if says else "incorrect", "score": round(score, 3),
            "reason": "consistent with the evidence" if says else "does not match the evidence / known facts"}
