"""scripts/adaptive_vs_static.py: the online loop really adapts, and the equal-accuracy read-off."""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from components import build_components
from config import load_config
from eval.run_benchmark import load_dataset
from eval.scoring import score_item
from scripts.adaptive_vs_static import cost_at_accuracy, run_adaptive, run_static


def test_adaptive_loop_updates_thresholds_and_static_does_not(tmp_path):
    cfg = load_config("mock")
    cfg.thresholds.accept["low"] = 0.95                     # start far too strict, so the optimizer has work to do
    cfg.optimizer = replace(cfg.optimizer, every_n=5, min_samples=3)
    comps = build_components(cfg, prefer_chroma=False)
    items = [it for it in load_dataset(split="test") if it["tier"] == "easy"][:20]
    score = lambda it, a: bool(score_item(it, a, judge=False, cfg=cfg).correct)  # noqa: E731
    rows = run_adaptive(cfg, comps, items, score, tmp_path)
    assert any(r["updated"] for r in rows) and rows[-1]["th_low"] < 0.95
    assert cfg.thresholds.accept["low"] == 0.95                                  # the caller's config is untouched
    st = run_static(cfg, comps, items, score)
    assert len(st) == 20 and all({"correct", "cost", "latency"} <= set(v) for v in st.values())


def test_cost_at_accuracy():
    curve = pd.DataFrame({"accuracy": [0.90, 0.92, 0.92, 0.95], "avg_cost": [1.0, 1.4, 1.2, 2.0]})
    r = cost_at_accuracy(curve, 0.935)
    assert r["in_range"] and r["cheapest_reaching"] == 2.0 and abs(r["interpolated"] - 1.6) < 1e-9
    assert not cost_at_accuracy(curve, 0.99)["in_range"]
