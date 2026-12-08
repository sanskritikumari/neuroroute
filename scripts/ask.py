"""Run the full NeuroRoute pipeline on one query from the terminal.

    python scripts/ask.py "What is the maximum daily dose of Zorvatin for adults?"
    python scripts/ask.py "..." --mock --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import load_config, sim_tag  # noqa: E402
from pipeline import neuroroute  # noqa: E402


def main() -> None:
    """Command line: route one query and print the answer, path, cost, escalations and trace."""
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--image", action="store_true", help="treat the query as having an image attached")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args()
    r = neuroroute(a.query, a.image, cfg=load_config("mock" if a.mock else None))
    if a.json:
        print(json.dumps(r.to_dict(), indent=1, default=str))
        return
    if r.simulated:
        print("\n*** SIMULATED (LLM_PROVIDER=mock): simulated models, not real API calls ***")
    print(f"\nanswer      {r.answer or '—'}{sim_tag('mock' if r.simulated else 'live', '   ')}")
    print(f"confidence  {r.confidence:.3f} (threshold {r.threshold:.2f}, {r.risk_tier} risk, {r.risk_category})")
    print(f"status      {r.status}")
    if r.review:
        print(f"review      {r.review['reason']}")
    tiers = " → ".join(s["tier"] for s in r.steps) or ("semantic cache (no model call)" if r.cache_hit else "none ran")
    print(f"tiers       {tiers}")
    print(f"cost        ${r.total_cost_usd:.6f}   latency {r.total_latency_ms:,.0f} ms   "
          f"models {', '.join(r.models_used) or '-'}")
    for e in r.escalations:
        print(f"  {'ESCALATE' if e['escalate'] else 'STOP    '}  {e['reason']}")
    print("trace:")
    for t in r.trace:
        print(f"  step {t['step']} stage {t['stage']}  {t['node_id']:<16}{t['status']:<8}{t['latency_ms']:8.1f} ms  "
              f"${t['cost_usd']:.6f}  cum ${t['cumulative_cost_usd']:.6f}  {t['answer'][:40]!r}"
              + (f"  ({t['skip_reason'] or t['error']})" if (t['skip_reason'] or t['error']) else ""))


if __name__ == "__main__":
    main()
