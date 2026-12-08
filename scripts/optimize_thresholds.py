"""Stream labelled questions through NeuroRoute and watch the thresholds adapt.

    python scripts/optimize_thresholds.py --mock               # offline demo on the train split
    python scripts/optimize_thresholds.py --limit 120 --every 20
    python scripts/optimize_thresholds.py --plot-only          # just re-plot logs/thresholds_history.jsonl

Each question is routed with its gold answer, so correctness is logged; the optimizer
updates the per-risk thresholds after every N labelled queries. Writes:
    <out>/runs.jsonl, <out>/thresholds_history.jsonl, <out>/thresholds.json, <out>/thresholds.png
(default <out> = results/optimizer_<mode>; pass --use-live-files to write the real logs/ and data/ files).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import sim_tag, ROOT, load_config  # noqa: E402
from eval.plots import plot_thresholds  # noqa: E402
from pipeline import NeuroRoute  # noqa: E402


def main() -> None:
    """Command line: stream labelled queries through NeuroRoute so the optimizer learns thresholds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--tier", default=None, help="easy | moderate | high_risk (default: all)")
    ap.add_argument("--repeat", type=int, default=1, help="stream the dataset this many times")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=None, help="update every N labelled queries")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--use-live-files", action="store_true")
    ap.add_argument("--noise", type=float, default=None,
                    help="mock only: simulate real-model miscalibration (e.g. 0.25); default off")
    a = ap.parse_args()

    cfg = load_config("mock" if a.mock else None)
    cfg.semantic_cache.enabled = False             # measure routing, not cache hits
    out = ROOT / "results" / f"optimizer_{cfg.mode}"
    if not a.use_live_files:
        out.mkdir(parents=True, exist_ok=True)
        cfg.log_path = out / "runs.jsonl"
        cfg.optimizer = replace(cfg.optimizer, thresholds_file=out / "thresholds.json",
                                history_file=out / "thresholds_history.jsonl")
    if a.every:
        cfg.optimizer = replace(cfg.optimizer, every_n=a.every)
    if a.noise is not None:
        cfg.mock_noise = a.noise
    if a.plot_only:
        print(plot_thresholds(cfg.optimizer.history_file, out / "thresholds.png"))
        return
    for p in (cfg.log_path, cfg.optimizer.history_file, cfg.optimizer.thresholds_file):
        if not a.use_live_files and Path(p).exists():
            Path(p).unlink()                                    # fresh demo run

    items = [i for i in json.loads((ROOT / "eval" / "dataset.json").read_text()) if not a.tier or i["tier"] == a.tier]
    items = (items[: a.limit] if a.limit else items) * a.repeat
    nr = NeuroRoute(cfg)
    start = dict(cfg.thresholds.accept)
    sim = f" · SIMULATED miscalibration noise={cfg.mock_noise}" if cfg.mode == "mock" and cfg.mock_noise else ""
    print(f"mode={cfg.mode}{sim_tag(cfg.mode)} questions={len(items)} update every {cfg.optimizer.every_n} · start {start}{sim}")
    correct = 0
    for i, it in enumerate(items, 1):
        r = nr.run(it["query"], gold=it["expected_answer"], answer_type=it["answer_type"])
        correct += bool(r.correct)
        for u in r.optimizer_update or []:
            if u["before"] != u["after"]:
                print(f"  after {i:>4} queries  {u['tier']:<6} {u['before']:.3f} → {u['after']:.3f}  "
                      f"({u['unnecessary_escalations']} unnecessary escalations, {u['confident_wrong']} confident-wrong)")
    print(f"accuracy {correct / len(items):.1%} · thresholds {start} → {dict(cfg.thresholds.accept)}")
    print("plot:", plot_thresholds(cfg.optimizer.history_file, out / "thresholds.png"))


if __name__ == "__main__":
    main()
