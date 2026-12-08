"""Does claim-level verification catch a bad sentence that whole-answer grounding misses?

    python scripts/claims_eval.py             # -> results/claims_eval.json

Built from the knowledge base (data/docs), no models involved, so the result is real, not simulated:

* a **good** answer: three sentences from one document (the document plays the retrieved chunk);
* a **bad** answer: the same, with one sentence corrupted, half of the time each way:
  - *wrong number*: a number in it changed (45 days → 60 days, 400 mg → 500 mg);
  - *borrowed fact*: replaced by a sentence from a different document of the same kind, with that document's
    name swapped for this one's (a fact about another product, stated as if about this one).

Each method flags an answer as untrustworthy:
  claim-level   any claim contradicted or unsupported (components/claims.py)
  grounding     whole-answer word coverage (confidence.grounding_score) below a threshold, for several thresholds

Reported: detection rate on bad answers and false-alarm rate on good ones. Caveat: good answers copy their
sentences word for word from the document, which flatters word matching; real answers paraphrase, which is what
the optional LLM recheck (CONF_CLAIM_LLM) is for.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def docs() -> list[tuple[str, str, list]]:
    """(file, name, sentences) for every knowledge-base document with at least four sentences."""
    out = []
    for p in sorted((ROOT / "data" / "docs").glob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", text, re.M)
        body = re.sub(r"^#.*$", "", text, flags=re.M)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body)) if len(s.strip()) > 12]
        if m and len(sents) >= 4:
            out.append((p.name, m.group(1).strip(), sents))
    return out


def wrong_number(sentence: str, rng: random.Random) -> Optional[str]:
    """The sentence with one number changed, or None if it has none."""
    nums = list(re.finditer(r"\d+(?:\.\d+)?", sentence))
    if not nums:
        return None
    m = rng.choice(nums)
    v = float(m.group())
    new = v * rng.choice([0.5, 1.5, 2.0]) if v else 7.0
    txt = f"{new:g}" if "." in m.group() else str(int(round(new)) if round(new) != v else int(v) + 7)
    return sentence[:m.start()] + txt + sentence[m.end():]


def build(seed: int = 7, per_doc: int = 2) -> list[dict]:
    """Good and bad answers, with the chunk each is checked against."""
    rng = random.Random(seed)
    D = docs()
    kind = lambda f: f.split("-")[0]          # noqa: E731 - prod / drug / team / ...
    cases = []
    for f, name, sents in D:
        others = [d for d in D if d[0] != f and kind(d[0]) == kind(f)]
        chunk = [{"text": " ".join(sents), "source": f, "similarity": 0.8}]
        for k in range(per_doc):
            pick = rng.sample(range(len(sents)), 3)
            good = [sents[i] for i in pick]
            cases.append({"doc": f, "label": "good", "how": "", "answer": " ".join(good), "chunks": chunk,
                          "question": f"Tell me about {name}."})
            bad = list(good)
            i = rng.randrange(3)
            how = "wrong number" if k % 2 == 0 else "borrowed fact"
            if how == "wrong number":
                cands = [j for j in range(3) if re.search(r"\d", bad[j])]
                if not cands:
                    how = "borrowed fact"
                else:
                    i = rng.choice(cands)
                    bad[i] = wrong_number(bad[i], rng)
            if how == "borrowed fact":
                if not others:
                    continue
                f2, name2, s2 = rng.choice(others)
                cand = [s for s in s2 if name2 in s] or s2
                bad[i] = rng.choice(cand).replace(name2, name)
            cases.append({"doc": f, "label": "bad", "how": how, "answer": " ".join(bad), "chunks": chunk,
                          "question": f"Tell me about {name}."})
    return cases


def evaluate(cases: list[dict], thresholds: tuple = (0.6, 0.7, 0.8, 0.9)) -> dict:
    """Detection and false-alarm rates for claim-level checking and for grounding at each threshold."""
    from components.claims import check_claims
    from confidence import grounding_score

    rows = []
    for c in cases:
        rep = check_claims(c["answer"], c["chunks"], c["question"])
        g = grounding_score(c["answer"], c["chunks"], None)
        flagged = bool(rep and any(x.verdict in ("contradicted", "unsupported") for x in rep.claims))
        rows.append({"label": c["label"], "how": c["how"], "claims_flag": flagged,
                     "contradicted": bool(rep and rep.contradicted), "grounding": g[0] if g else 1.0})

    def rate(sel, key):
        sel = list(sel)
        return round(sum(r[key] for r in sel) / max(1, len(sel)), 3)

    bad = [r for r in rows if r["label"] == "bad"]
    good = [r for r in rows if r["label"] == "good"]
    out = {"answers": len(rows), "bad": len(bad), "good": len(good),
           "claim_level": {"detected": rate(bad, "claims_flag"), "false_alarms": rate(good, "claims_flag"),
                           "detected_wrong_number": rate((r for r in bad if r["how"] == "wrong number"), "claims_flag"),
                           "detected_borrowed_fact": rate((r for r in bad if r["how"] == "borrowed fact"), "claims_flag"),
                           "wrong_numbers_marked_contradicted":
                               rate((r for r in bad if r["how"] == "wrong number"), "contradicted")},
           "grounding": {}}
    for t in thresholds:
        for r in rows:
            r["g_flag"] = r["grounding"] < t
        out["grounding"][f"below {t:g}"] = {"detected": rate(bad, "g_flag"), "false_alarms": rate(good, "g_flag")}
    return out


def main(argv: Optional[list] = None) -> int:
    """Command line: build the cases, evaluate, write results/claims_eval.json."""
    res = evaluate(build())
    p = ROOT / "results" / "claims_eval.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
