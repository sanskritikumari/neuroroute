"""Build eval/dataset.json from the chunks in eval/dataset_parts/ and validate it.

    python eval/build_eval_dataset.py

180 items, 60 per tier:
    easy        dataset_parts/easy.json                 40 factual + 20 simple arithmetic / conversions
    moderate    dataset_parts/docs_items.py             30 questions answerable only from data/docs
                dataset_parts/moderate_math.py          30 GSM8K-style word problems (answers computed)
    high_risk   dataset_parts/docs_items.py             20 formulary + MSA questions from data/docs
                dataset_parts/high_risk.json            40 medical / legal / financial / tricky reasoning

Each item: {id, query, tier, expected_answer, answer_type, needs_docs}
  answer_type: exact (alternatives separated by " | "), numeric, or free_text (";"-separated key points,
  scored by an LLM judge).

Validation (the build fails loudly on any problem):
  * exactly 60 items per tier, unique ids and queries, exactly the six fields, a valid answer_type
  * numeric answers parse as numbers; math answers equal their computed solution
  * every docs-based answer actually appears in the text of data/docs
  * checked financial / reasoning calculations match their stated answers
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT  # noqa: E402
from eval.dataset_parts.docs_items import high_risk_docs, moderate_docs  # noqa: E402
from eval.dataset_parts.moderate_math import MATH  # noqa: E402
from eval.scoring import ANSWER_TYPES, alternatives, parse_numbers  # noqa: E402

PARTS = ROOT / "eval" / "dataset_parts"
FIELDS = ("id", "query", "tier", "expected_answer", "answer_type", "needs_docs")
PER_TIER = 60

# independent checks for hand-written numeric answers in the high-risk chunk
CHECKS = {
    "compounded once a year": 1000 * 1.05 ** 2,
    "simple interest on $5,000": 5000 * 0.04 * 3,
    "rule of 72": 72 / 8,
    "falls 50% and then rises 50%": (0.5 * 1.5 - 1) * 100,
    "24% APR": 24 / 12,
    "3% annual inflation": 100 / 1.03,
    "save 15% of it": 60000 * 0.15 / 12,
    "discounted by 20%, then 10% sales tax": 50 * 0.8 * 1.1,
    "bat and a ball": (1.10 - 1.00) / 2,
}


def fmt(v: float) -> str:
    """Format a numeric answer: integers without decimals, others to 2 decimals."""
    v = round(v, 2)
    return str(int(v)) if v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")


def load_tiers() -> dict[str, list[dict]]:
    """Load the item chunks from eval/dataset_parts, grouped by tier."""
    easy = [{**x, "needs_docs": False} for x in json.loads((PARTS / "easy.json").read_text())]
    math = [{"query": q, "expected_answer": fmt(eval(expr, {"__builtins__": {}})), "answer_type": "numeric",
             "needs_docs": False} for q, expr in MATH]                       # solutions are plain arithmetic
    hr_hand = [{k: v for k, v in x.items() if k != "category"} for x in json.loads((PARTS / "high_risk.json").read_text())]
    return {"easy": easy, "moderate": moderate_docs() + math, "high_risk": high_risk_docs() + hr_hand}


def validate(items: list[dict], docs_text: str) -> list[str]:
    """Problems with the dataset (ids, fields, tier sizes, answers present in the docs); empty when valid."""
    errs = []
    ids, queries = set(), set()
    for it in items:
        if tuple(it) != FIELDS:
            errs.append(f"{it.get('id')}: fields {tuple(it)} != {FIELDS}")
        if it["id"] in ids or it["query"] in queries:
            errs.append(f"{it['id']}: duplicate id or query")
        ids.add(it["id"])
        queries.add(it["query"])
        if it["answer_type"] not in ANSWER_TYPES:
            errs.append(f"{it['id']}: bad answer_type {it['answer_type']}")
        if it["answer_type"] == "numeric" and not parse_numbers(alternatives(it["expected_answer"])[0]):
            errs.append(f"{it['id']}: numeric answer has no number")
        if it["needs_docs"] and it["expected_answer"] not in ("yes", "no"):
            alts = alternatives(it["expected_answer"])
            if not any(a in docs_text for a in alts):
                errs.append(f"{it['id']}: docs answer {alts} not found in data/docs")
        for key, val in CHECKS.items():
            if key in it["query"] and abs(parse_numbers(it["expected_answer"])[0] - round(val, 2)) > 0.005:
                errs.append(f"{it['id']}: check '{key}' gives {val:.4f}, item says {it['expected_answer']}")
    for tier in ("easy", "moderate", "high_risk"):
        n = sum(it["tier"] == tier for it in items)
        if n != PER_TIER:
            errs.append(f"tier {tier}: {n} items, expected {PER_TIER}")
    return errs


def build() -> list[dict]:
    """Assemble, validate and return the 180 items."""
    items = []
    for tier, prefix in (("easy", "E"), ("moderate", "M"), ("high_risk", "H")):
        for i, x in enumerate(load_tiers()[tier], 1):
            items.append({"id": f"{prefix}{i:03d}", "query": x["query"], "tier": tier,
                          "expected_answer": x["expected_answer"], "answer_type": x["answer_type"],
                          "needs_docs": bool(x["needs_docs"])})
    docs_text = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "data" / "docs").glob("*.md"))
    errs = validate(items, docs_text)
    if errs:
        raise SystemExit("dataset validation failed:\n  " + "\n  ".join(errs))
    return items


def main() -> None:
    """Write eval/dataset.json and print its composition."""
    items = build()
    out = ROOT / "eval" / "dataset.json"
    out.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    from collections import Counter

    print(f"wrote {len(items)} items -> {out}")
    print("  per tier:", dict(Counter(i["tier"] for i in items)))
    print("  answer types:", dict(Counter((i["tier"], i["answer_type"]) for i in items)))
    print("  needs_docs:", dict(Counter((i["tier"], i["needs_docs"]) for i in items)))


if __name__ == "__main__":
    main()
