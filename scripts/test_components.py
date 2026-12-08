"""Call each component once and print what it returned.

    python scripts/test_components.py            # live if API keys are set, else mock
    python scripts/test_components.py --mock     # force offline mode

Checks every result has the shared schema and exits non-zero if any component
errored or broke it. That makes this a quick health check for keys, model
names, ChromaDB and the network before a demo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from components import Calculator, LargeLLM, RAG, SmallLLM, Verifier  # noqa: E402
from config import sim_tag, load_config  # noqa: E402

KEYS = {"answer", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "logprobs", "metadata"}


def show(name: str, res: dict) -> bool:
    """Print one component result; returns True when it has no error."""
    missing = KEYS - set(res)
    err = res.get("metadata", {}).get("error")
    status = "FAIL" if (missing or err) else "ok"
    print(f"\n[{status}] {name}")
    print(f"  answer        {res.get('answer')!r}")
    print(f"  latency_ms    {res.get('latency_ms')}")
    print(f"  tokens        in {res.get('input_tokens')} / out {res.get('output_tokens')}")
    print(f"  cost_usd      {res.get('cost_usd'):.8f}")
    print(f"  logprobs      {res.get('logprobs')}")
    meta = {k: v for k, v in res.get("metadata", {}).items() if k not in ("chunks", "raw_text")}
    print(f"  metadata      {json.dumps(meta, default=str)[:400]}")
    if "chunks" in res.get("metadata", {}):
        for c in res["metadata"]["chunks"]:
            print(f"    chunk {c['source']:<28} sim={c['similarity']:.3f}  {c['text'][:70]!r}")
    for k in ("verdict", "score", "reason"):
        if k in res:
            print(f"  {k:<13} {res[k]}")
    if missing:
        print(f"  missing keys: {sorted(missing)}")
    return status == "ok"


def main() -> None:
    """Command line: call each component once and report pass / fail."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    cfg = load_config("mock" if args.mock else None)
    print(f"mode={cfg.mode}{sim_tag(cfg.mode)}  small={cfg.small.provider}:{cfg.small.model}  large={cfg.large.provider}:{cfg.large.model}  "
          f"verifier={cfg.verifier.provider}:{cfg.verifier.model}")

    ok = []
    rag = RAG(cfg)
    q_rag = "Who leads the team that owns Helix Orbit Max?"
    r_rag = rag.run(q_rag, {"multi_hop": True})
    ok.append(show(f"rag ({r_rag['metadata'].get('backend')})  {q_rag}", r_rag))

    q = "What is the capital of Kenya?"
    ok.append(show(f"small_llm  {q}", SmallLLM(cfg).run(q)))

    r_large = LargeLLM(cfg).run(q_rag, {"chunks": r_rag["metadata"].get("chunks", [])})
    ok.append(show(f"large_llm (with RAG chunks)  {q_rag}", r_large))

    calc = Calculator(cfg)
    q_calc = "What is 784 times 63 minus 2440 divided by 8 plus 91?"
    ok.append(show(f"calculator (rules)  {q_calc}", calc.run(q_calc)))
    q_word = "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?"
    ok.append(show(f"calculator (LLM extraction)  {q_word}", calc.run(q_word)))

    ok.append(show(f"verifier  {q_rag} -> {r_large['answer']!r}",
                   Verifier(cfg).verify(q_rag, r_large["answer"], {"chunks": r_rag["metadata"].get("chunks", [])})))

    print(f"\n{sum(ok)}/{len(ok)} component checks passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
