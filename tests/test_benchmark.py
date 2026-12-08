"""eval/baselines.py + eval/run_benchmark.py tests (mock mode, temp cache)."""
from __future__ import annotations

import copy

import pandas as pd
import pytest

import components.providers as providers
from components import build_components
from config import load_config
from eval.baselines import SYSTEMS, build_systems
from eval.cache import ResultCache
from eval.run_benchmark import load_dataset, run_benchmark, summarize, to_markdown


@pytest.fixture(scope="module")
def cfg():
    return load_config("mock")


@pytest.fixture(scope="module")
def comps(cfg):
    return build_components(cfg, prefer_chroma=False)


@pytest.fixture
def items():
    return load_dataset(limit=6)          # 2 per tier


def count_calls(monkeypatch):
    n = {"calls": 0}
    orig = providers.MockProvider.complete

    def counted(self, *a, **k):
        n["calls"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(providers.MockProvider, "complete", counted)
    return n


# ----------------------------------------------------------------- systems
def test_four_systems_and_their_paths(cfg, comps):
    s = build_systems(cfg, comps)
    assert tuple(s) == SYSTEMS
    q = "What is the refund window for Helix Atlas Pro, in days?"
    assert s["always_small"].run(q)["path"] == ["small_llm"]
    assert s["always_large"].run(q)["path"] == ["large_llm"]
    r = s["fixed_rag_medium"].run(q)
    assert r["path"] == ["rag", "medium_llm"] and r["router_cost_usd"] == 0 and r["selfcons_cost_usd"] == 0
    n = s["neuroroute"].run(q)
    assert n["router_cost_usd"] > 0 and n["first_tier"] in ("small", "rag_medium", "large", "multi_verify")


def test_neuroroute_runs_frozen(cfg, comps, tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIZER_THRESHOLDS_FILE", str(tmp_path / "th.json"))
    nr = build_systems(cfg, comps, ["neuroroute"])["neuroroute"]
    assert nr.cfg.optimizer.enabled is False and nr.fingerprint()["thresholds"] == nr.thresholds
    nr.run("What is the capital of Kenya?")
    assert not (tmp_path / "th.json").exists()


# ----------------------------------------------------------------- caching
def test_rerun_is_free(cfg, comps, items, tmp_path, monkeypatch):
    cache = ResultCache(tmp_path / "cache")
    calls = count_calls(monkeypatch)
    df1 = run_benchmark(cfg, items, workers=2, cache=cache, components=comps)
    first = calls["calls"]
    assert len(df1) == len(items) * 4 and first > 0 and not df1["cached"].any()
    df2 = run_benchmark(cfg, items, workers=2, cache=ResultCache(tmp_path / "cache"), components=comps)
    assert calls["calls"] == first                                 # no model calls at all on the rerun
    assert df2["cached"].all() and df2["score_cached"].all()
    pd.testing.assert_series_equal(df1["answer"], df2["answer"])


def test_cache_invalidates_when_config_changes(cfg, comps, items, tmp_path):
    cache = ResultCache(tmp_path / "cache")
    run_benchmark(cfg, items[:2], ["always_large"], 1, cache, components=comps)
    c2 = copy.deepcopy(cfg)
    from dataclasses import replace
    c2.large = replace(c2.large, model="some-other-large-model")
    df = run_benchmark(c2, items[:2], ["always_large"], 1, ResultCache(tmp_path / "cache"), components=comps)
    assert not df["cached"].any()


def test_failures_are_recorded_and_not_cached(cfg, comps, items, tmp_path, monkeypatch):
    from eval import baselines

    def boom(self, query):
        raise RuntimeError("provider down")

    monkeypatch.setattr(baselines.FixedSystem, "run", boom)
    cache = ResultCache(tmp_path / "cache")
    df = run_benchmark(cfg, items[:1], ["always_small"], 1, cache, components=comps)
    assert df.iloc[0]["error"].startswith("RuntimeError") and not df.iloc[0]["correct"]
    assert not (tmp_path / "cache" / "always_small").exists()


# ----------------------------------------------------------------- summary
def rows(system, data):
    return [{"system": system, "tier": t, "correct": c, "cost_usd": cost, "latency_ms": ms, "escalated": e,
             "cheap_path": cheap, "router_cost_usd": rc, "router_latency_ms": rl, "error": ""}
            for t, c, cost, ms, e, cheap, rc, rl in data]


def test_summary_metrics():
    df = pd.DataFrame(
        rows("always_large", [("easy", True, 0.01, 1000, False, False, 0, 0), ("moderate", True, 0.01, 1000, False, False, 0, 0),
                              ("high_risk", False, 0.01, 3000, False, False, 0, 0), ("high_risk", True, 0.01, 1000, False, False, 0, 0)])
        + rows("neuroroute", [("easy", True, 0.001, 100, False, True, 0.0001, 10),
                              ("moderate", False, 0.002, 200, False, True, 0.0001, 10),     # hard, cheap, wrong → misroute
                              ("high_risk", True, 0.004, 2000, True, False, 0.0001, 10),
                              ("high_risk", True, 0.001, 100, True, True, 0.0001, 10)]))   # hard, cheap, right → fine
    s = summarize(df)
    nr, lg = s.loc["neuroroute"], s.loc["always_large"]
    assert nr["accuracy"] == 0.75 and lg["accuracy"] == 0.75 and nr["acc_moderate"] == 0.0
    assert nr["escalation_rate"] == 0.5
    assert nr["misroute_rate"] == pytest.approx(1 / 3)                          # 1 of 3 hard queries
    assert nr["router_overhead_cost_pct"] == pytest.approx(100 * 0.0004 / 0.008)
    assert nr["router_overhead_latency_pct"] == pytest.approx(100 * 40 / 2400)
    assert lg["p95_latency_ms"] == pytest.approx(pd.Series([1000, 1000, 3000, 1000]).quantile(0.95))
    assert nr["cost_reduction_vs_large_pct"] == pytest.approx(80.0)
    assert nr["accuracy_vs_large_pct"] == pytest.approx(100.0)
    md = to_markdown(s)
    assert "Misroute rate" in md and "| neuroroute |" in md


def test_load_dataset_limit_spreads_over_tiers():
    d = load_dataset(limit=9)
    assert [x["tier"] for x in d].count("easy") == 3 and {x["tier"] for x in d} == {"easy", "moderate", "high_risk"}


def test_summary_counts_the_human_review_exit():
    import pandas as pd

    from eval.run_benchmark import summarize, to_markdown

    rows = []
    for i, (review, correct) in enumerate([(True, False), (True, False), (True, True), (False, True), (False, False)]):
        rows.append({"system": "neuroroute", "tier": "high_risk", "correct": correct, "cost_usd": 0.001,
                     "latency_ms": 100.0, "escalated": False, "router_cost_usd": 0.0, "router_latency_ms": 0.0,
                     "cheap_path": False, "error": "", "needs_review": review})
    s = summarize(pd.DataFrame(rows))
    r = s.loc["neuroroute"]
    assert (r["needs_review"], r["review_truly_wrong"], r["review_wrongly_flagged"]) == (3, 2, 1)
    assert "Review: truly wrong" in to_markdown(s)
