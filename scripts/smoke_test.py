"""Smoke test: five queries through ``neuroroute(query)``, printing path, confidence, cost and latency for each.

    python scripts/smoke_test.py

Runs live when GROQ_API_KEY / GEMINI_API_KEY are set, otherwise in mock mode (offline). Queries: 2 easy,
1 RAG (private docs), 1 math, 1 high-risk. Exits with 1 if any query raises or returns no answer.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CONFIG, sim_tag  # noqa: E402
from pipeline import neuroroute  # noqa: E402

QUERIES = [
    ("easy", "What is the capital of Kenya?"),
    ("easy", "What is the chemical symbol for gold?"),
    ("rag", "What is the refund window for Helix Atlas Pro?"),
    ("math", "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?"),
    ("high-risk", "What is the maximum daily dose of Zorvatin for adults?"),
]


def main() -> int:
    """Command line: run the five smoke queries and print path, confidence, cost and latency."""
    print(f"NeuroRoute smoke test · mode {CONFIG.mode}{sim_tag(CONFIG.mode)}\n")
    print(f"{'kind':<10} {'answer':<22} {'path':<52} {'conf':>5} {'cost':>11} {'latency':>9}  status")
    failures = 0
    t0 = time.perf_counter()
    for kind, q in QUERIES:
        try:
            r = neuroroute(q)
        except Exception:  # noqa: BLE001 - report every query, then fail at the end
            failures += 1
            print(f"{kind:<10} EXCEPTION for {q!r}\n{traceback.format_exc()}")
            continue
        ok = bool(r.answer) and r.status != "failed"
        failures += not ok
        path = " → ".join(r.path)
        print(f"{kind:<10} {r.answer[:21]:<22} {path[:51]:<52} {r.confidence:>5.2f} ${r.total_cost_usd:>10.6f} "
              f"{r.total_latency_ms:>7.0f}ms  {r.status}{' (escalated)' if r.escalated else ''}{sim_tag(CONFIG.mode, ' ')}")
        if not ok:
            err = next((t["error"] for t in r.trace if t.get("error")), "no answer")
            print(f"{'':<10} ↳ {err[:150]}")
    print(f"\n{len(QUERIES) - failures}/{len(QUERIES)} ok in {time.perf_counter() - t0:.1f}s"
          + ("" if CONFIG.mode == "live" else " · SIMULATED (LLM_PROVIDER=mock): set API keys and LLM_PROVIDER=live "
                                               "in .env for a real run"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
