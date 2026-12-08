"""Public benchmark subsets, run alongside NeuroRoute's own dataset.

    python eval/public.py --download        # fetch the sources (GitHub), rebuild eval/public/*.jsonl
    python eval/public.py                   # rebuild from eval/public/raw/ (already downloaded)
    python eval/run_benchmark.py --public --split all --systems ...      # benchmark on them

| subset    | source (licence)                                             | questions | tier      | scored as |
|-----------|--------------------------------------------------------------|-----------|-----------|-----------|
| gsm8k     | GSM8K test, openai/grade-school-math (MIT)                   | 60        | moderate  | numeric (the number after ####) |
| nq_open   | Natural Questions open dev, google-research-datasets (CC BY-SA 3.0 data) | 60 | easy | exact, any listed answer |
| pubmedqa  | PubMedQA expert-labelled PQA-L, pubmedqa/pubmedqa (MIT)       | 60        | high_risk | exact: yes / no / maybe |
| triviaqa  | TriviaQA unfiltered dev (Apache 2.0), only if you add the file | 60       | easy      | exact, any alias |

**TriviaQA** is not downloaded automatically: its hosts (the University of Washington and Hugging Face) were not
reachable where this was built. Put ``unfiltered-web-dev.json`` (or any TriviaQA JSON with a "Data" list) in
``eval/public/raw/`` and rerun ``python eval/public.py``; it is picked up as a fourth subset. Natural Questions
(open) stands in as the open-domain trivia set meanwhile.

Subsets are fixed: a seeded sample (seed 13) of each source, so every run scores the same questions. PubMedQA
questions carry their abstract as context ("Context: ..."), as the benchmark intends (reasoning-required setting).
In mock mode the simulator answers them from its reference pool like the own dataset, so those numbers are
SIMULATED; the subsets matter most for live runs, where they are real public questions with known answers.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "eval" / "public"
RAW = DIR / "raw"
N = 60
SEED = 13
SOURCES = {
    "gsm8k": ("gsm8k_test.jsonl",
              "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"),
    "nq_open": ("nq_open_dev.jsonl",
                "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.dev.jsonl"),
    "pubmedqa": ("pubmedqa_ori_pqal.json", "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"),
}
SUBSETS = ("gsm8k", "nq_open", "pubmedqa", "triviaqa")
TIER = {"gsm8k": "moderate", "nq_open": "easy", "pubmedqa": "high_risk", "triviaqa": "easy"}
CONTEXT_CHARS = 1500


def download(raw: Path = RAW) -> None:
    """Fetch the GSM8K, Natural Questions and PubMedQA source files into ``raw``."""
    raw.mkdir(parents=True, exist_ok=True)
    for name, (fname, url) in SOURCES.items():
        print(f"  {name}: {url}")
        with urllib.request.urlopen(url, timeout=120) as r:          # noqa: S310 - fixed https GitHub URLs
            (raw / fname).write_bytes(r.read())


def _sample(rows: list, n: int, name: str) -> list:
    rng = random.Random(f"{SEED}:{name}")
    idx = sorted(rng.sample(range(len(rows)), min(n, len(rows))))
    return [rows[i] for i in idx]


def gsm8k(raw: Path, n: int = N) -> list[dict]:
    """Grade-school maths word problems; the gold answer is the number after "####"."""
    rows = [json.loads(ln) for ln in (raw / SOURCES["gsm8k"][0]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for i, r in zip(range(10**6), _sample(rows, n, "gsm8k")):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm8k-{i:03d}", "query": r["question"].strip(), "tier": TIER["gsm8k"],
                    "expected_answer": gold, "answer_type": "numeric", "needs_docs": False, "source": "gsm8k"})
    return out


def nq_open(raw: Path, n: int = N) -> list[dict]:
    """Open-domain factoid questions from Google search logs; any listed short answer counts."""
    rows = [json.loads(ln) for ln in (raw / SOURCES["nq_open"][0]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if all("|" not in a for a in r["answer"])]
    out = []
    for i, r in enumerate(_sample(rows, n, "nq_open")):
        q = r["question"].strip()
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        out.append({"id": f"nq-{i:03d}", "query": q, "tier": TIER["nq_open"], "expected_answer": "|".join(r["answer"]),
                    "answer_type": "exact", "needs_docs": False, "source": "nq_open"})
    return out


def pubmedqa(raw: Path, n: int = N) -> list[dict]:
    """Biomedical research questions answered yes / no / maybe from the paper's abstract (given as context)."""
    data = json.loads((raw / SOURCES["pubmedqa"][0]).read_text(encoding="utf-8"))
    rows = [(pmid, d) for pmid, d in sorted(data.items())]
    out = []
    for i, (pmid, d) in enumerate(_sample(rows, n, "pubmedqa")):
        ctx = re.sub(r"\s+", " ", " ".join(d["CONTEXTS"]))[:CONTEXT_CHARS].rsplit(" ", 1)[0]
        q = f"{d['QUESTION'].strip()}\n\nContext: {ctx} …\n\nAnswer yes, no or maybe."
        out.append({"id": f"pubmedqa-{i:03d}", "query": q, "tier": TIER["pubmedqa"],
                    "expected_answer": d["final_decision"], "answer_type": "exact", "needs_docs": False,
                    "source": "pubmedqa", "pmid": pmid})
    return out


def triviaqa(raw: Path, n: int = N) -> list[dict]:
    """TriviaQA, if a TriviaQA JSON file (with a "Data" list) has been put in ``raw``; else []."""
    files = sorted(raw.glob("*trivia*.json")) + sorted(raw.glob("*-dev.json"))
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8")).get("Data", [])
        except (OSError, ValueError, AttributeError):
            continue
        out = []
        for i, r in enumerate(_sample(data, n, "triviaqa")):
            a = r["Answer"]
            alts = list(dict.fromkeys([a.get("Value", "")] + a.get("Aliases", [])))
            out.append({"id": f"triviaqa-{i:03d}", "query": r["Question"].strip(), "tier": TIER["triviaqa"],
                        "expected_answer": "|".join(x for x in alts if x and "|" not in x), "answer_type": "exact",
                        "needs_docs": False, "source": "triviaqa"})
        return out
    return []


def build(raw: Path = RAW, out_dir: Path = DIR, n: int = N) -> dict:
    """Write eval/public/<subset>.jsonl for every source present in ``raw``; returns {subset: count}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, fn in (("gsm8k", gsm8k), ("nq_open", nq_open), ("pubmedqa", pubmedqa), ("triviaqa", triviaqa)):
        try:
            items = fn(raw, n)
        except FileNotFoundError:
            continue
        if items:
            (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items),
                                                   encoding="utf-8")
            counts[name] = len(items)
    return counts


def load_public(subsets: Optional[list] = None, directory: Path = DIR) -> list[dict]:
    """Items of the built public subsets (all present ones, or ``subsets``), each with ``split = "public"``."""
    items = []
    for name in subsets or SUBSETS:
        p = directory / f"{name}.jsonl"
        if p.exists():
            items += [{**json.loads(ln), "split": "public"} for ln in p.read_text(encoding="utf-8").splitlines()
                      if ln.strip()]
    return items


def main(argv: Optional[list] = None) -> int:
    """Command line: (download and) build the subsets."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the sources from GitHub first")
    ap.add_argument("-n", type=int, default=N, help="questions per subset")
    a = ap.parse_args(argv)
    if a.download:
        download()
    counts = build(n=a.n)
    if not counts:
        print("no sources in eval/public/raw/: run with --download", file=sys.stderr)
        return 1
    print("built " + ", ".join(f"{k} ({v})" for k, v in counts.items()) + f" -> {DIR}")
    if "triviaqa" not in counts:
        print("triviaqa: not built (add a TriviaQA JSON to eval/public/raw/ to include it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
