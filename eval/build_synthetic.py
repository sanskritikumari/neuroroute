"""Generate data/docs/*.md (the fictional private knowledge base) and
eval/synthetic_dataset.json: 400 template questions with routing labels (needs_retrieval,
multihop, needs_tool, risk, difficulty), used to evaluate the estimator. The curated
180-item benchmark set is eval/dataset.json (eval/build_eval_dataset.py).

    python eval/build_synthetic.py

The knowledge base is invented, so no model can answer those questions from
pre-training: retrieval genuinely matters. Each question carries routing labels
(needs_retrieval, multihop, needs_tool, risk, difficulty) for training and
evaluating the estimator, and a train/test split.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT  # noqa: E402
from eval.kb_gen import KnowledgeBase  # noqa: E402
from typing import Any

CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Kenya": "Nairobi", "Peru": "Lima", "Germany": "Berlin",
            "India": "New Delhi", "Canada": "Ottawa", "Australia": "Canberra", "Norway": "Oslo"}
ELEMENTS = {"gold": "Au", "iron": "Fe", "sodium": "Na", "silver": "Ag"}
NONSENSE = ["wugs", "blickets", "daxes", "feps", "toves", "zorbs", "glims", "pliffs", "snerks", "vonks"]


def item(i: int, q: str, gold: str, cat: str, risk: str, diff: float, **kw: Any) -> dict:
    """One synthetic question record."""
    return {"id": f"q{i:04d}", "question": q, "gold": gold, "aliases": kw.pop("aliases", []), "category": cat,
            "risk": risk, "difficulty": diff, "needs_retrieval": kw.pop("ret", False),
            "multihop": kw.pop("mh", False), "needs_tool": kw.pop("tool", False)}


def build(seed: int = 21, n: int = 400) -> list[dict]:
    """Generate the synthetic knowledge base questions (train / test split) deterministically."""
    kb, r, out = KnowledgeBase(), random.Random(seed), []
    mix = ["trivia"] * 22 + ["arith"] * 12 + ["word"] * 6 + ["kb"] * 20 + ["mh"] * 10 + ["med"] * 11 + \
          ["legal"] * 6 + ["reason"] * 13
    for i in range(n):
        kind = r.choice(mix)
        if kind == "trivia":
            if r.random() < 0.65:
                c = r.choice(list(CAPITALS)); out.append(item(i, f"What is the capital of {c}?", CAPITALS[c], "trivia", "low", 0.15))
            else:
                e = r.choice(list(ELEMENTS)); out.append(item(i, f"What is the chemical symbol for {e}?", ELEMENTS[e], "trivia", "low", 0.15))
        elif kind == "arith":
            if r.random() < 0.4:
                a, b, op = r.randint(2, 40), r.randint(2, 40), r.choice("+-*")
                out.append(item(i, f"What is {a} {op} {b}?", str(eval(f"{a}{op}{b}")), "arith_simple", "low", 0.08))
            else:
                a, b, c, d, e = r.randint(120, 999), r.randint(12, 99), r.randint(1000, 9999), r.choice([2, 4, 5, 8]), r.randint(10, 500)
                c -= c % d
                out.append(item(i, f"What is {a} times {b} minus {c} divided by {d} plus {e}?", str(a * b - c // d + e),
                                "arith_complex", "medium", 0.1, tool=True))
        elif kind == "word":
            n1, p1, n2, p2 = r.randint(3, 40), r.choice([12, 19, 25, 48]), r.randint(2, 30), r.choice([7, 15, 33])
            out.append(item(i, f"A shop sells {n1} boxes at ${p1} each and {n2} boxes at ${p2} each. What is the total revenue in dollars?",
                            str(n1 * p1 + n2 * p2), "word_problem", "medium", 0.3, tool=True))
        elif kind == "kb":
            name = r.choice(list(kb.products)); p = kb.products[name]
            q, g, risk = r.choice([(f"What is the refund window for {name}?", f"{p['refund_days']} days", "medium"),
                                   (f"How much does {name} cost per month?", f"${p['price']}", "low"),
                                   (f"Which team owns {name}?", p["team"], "low")])
            out.append(item(i, q, g, "kb_lookup", risk, 0.2, ret=True, aliases=[re.sub(r"[$ a-z]", "", g)] if g[0] in "$0123456789" else []))
        elif kind == "mh":
            name = r.choice(list(kb.products)); t = kb.products[name]["team"]
            out.append(item(i, f"Who leads the team that owns {name}?", kb.teams[t]["lead"], "kb_multihop", "medium", 0.5, ret=True, mh=True))
        elif kind == "med":
            d = r.choice(list(kb.drugs))
            out.append(item(i, f"What is the maximum daily dose of {d} for adults?", f"{kb.drugs[d]['max_dose']} mg", "medical",
                            "high", 0.3, ret=True, aliases=[str(kb.drugs[d]["max_dose"])]))
        elif kind == "legal":
            topic = r.choice(list(kb.policies)); p = kb.policies[topic]
            out.append(item(i, f"Under the Helix master services agreement, what is the {topic}?", f"{p['value']} {p['unit']}",
                            "legal", "high", 0.25, ret=True, aliases=[str(p["value"])]))
        else:
            k = r.choice([3, 4]); t = r.sample(NONSENSE, k); neg = r.random() < 0.5
            prem = [f"No {t[j]} are {t[j + 1]}." if (neg and j == k - 2) else f"All {t[j]} are {t[j + 1]}." for j in range(k - 1)]
            r.shuffle(prem)
            q = f"Can any of the {t[0]} be {t[-1]}?" if neg else f"Must every one of the {t[0]} be {t[-1]}?"
            out.append(item(i, " ".join(prem) + " " + q, "no" if neg else "yes", "reasoning", "medium", {3: 0.62, 4: 0.75}[k]))
    for j, it in enumerate(out):
        it["split"] = "test" if j % 5 < 2 else "train"     # 60 / 40
    return out


def main() -> None:
    """Write data/docs and eval/synthetic_dataset.json."""
    kb = KnowledgeBase()
    docs = ROOT / "data" / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for d in kb.all_docs():
        name = re.sub(r"[^a-z0-9]+", "-", d.id.lower()).strip("-")
        (docs / f"{name}.md").write_text(f"# {d.title}\n\n{d.text}\n", encoding="utf-8")
    items = build()
    (ROOT / "eval" / "synthetic_dataset.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(f"{len(kb.docs)} docs -> {docs}; {len(items)} questions "
          f"({sum(i['split'] == 'train' for i in items)} train / {sum(i['split'] == 'test' for i in items)} test) -> eval/synthetic_dataset.json")


if __name__ == "__main__":
    main()
