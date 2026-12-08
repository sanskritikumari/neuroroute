"""Dev/test split, dev-only tuning, and the leak guards."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from config import TUNABLE, apply_tuned, get_param, load_config
from eval.splits import filter_split, load_split, make_split

ITEMS = json.load(open("eval/dataset.json"))


def test_committed_split_is_disjoint_complete_and_40_60():
    sp = load_split()
    dev, test = set(sp["dev"]), set(sp["test"])
    assert not dev & test and dev | test == {i["id"] for i in ITEMS}
    assert (len(dev), len(test)) == (72, 108)
    tiers = {i["id"]: i["tier"] for i in ITEMS}
    assert Counter(tiers[i] for i in dev) == {"easy": 24, "moderate": 24, "high_risk": 24}


def test_split_is_deterministic_and_matches_the_committed_file():
    a, b = make_split(ITEMS), make_split(ITEMS)
    assert a == b and a["dev"] == load_split()["dev"]


def test_split_is_stratified_within_tiers():
    sp = make_split(ITEMS)
    dev = set(sp["dev"])
    groups: dict = {}
    for it in ITEMS:
        groups.setdefault((it["tier"], it["answer_type"], it["needs_docs"]), []).append(it["id"] in dev)
    for k, g in groups.items():
        assert abs(sum(g) - 0.4 * len(g)) <= 1, (k, sum(g), len(g))       # each group within one item of 40%


def test_filter_and_load_dataset():
    from eval.run_benchmark import load_dataset

    assert len(filter_split(ITEMS, "dev")) == 72 and len(load_dataset(split="test")) == 108
    assert len(load_dataset(split="all")) == 180
    with pytest.raises(ValueError):
        filter_split(ITEMS, "train")


def test_tuned_file_applies_and_env_wins(tmp_path, monkeypatch):
    p = tmp_path / "tuned.json"
    p.write_text(json.dumps({"mode": "mock", "split": "dev", "created": "x",
                             "params": {"accept.low": 0.83, "graph.rag_large_difficulty": 0.6, "bogus": 1}}))
    monkeypatch.setenv("TUNED_FILE", str(p))
    c = load_config("mock")
    assert get_param(c, "accept.low") == 0.83 and get_param(c, "graph.rag_large_difficulty") == 0.6
    assert c.tuned["split"] == "dev" and "bogus" not in c.tuned["params"]
    monkeypatch.setenv("ACCEPT_LOW", "0.71")
    assert get_param(load_config("mock"), "accept.low") == 0.71
    assert get_param(load_config("mock", apply_tuning=False), "graph.rag_large_difficulty") == 0.4


def test_simulator_tuning_never_reaches_live(tmp_path, monkeypatch):
    p = tmp_path / "tuned.json"
    p.write_text(json.dumps({"mode": "mock", "params": {"accept.low": 0.9}}))
    monkeypatch.setenv("TUNED_FILE", str(p))
    monkeypatch.setenv("GROQ_API_KEY", "x")
    c = load_config("live")
    assert get_param(c, "accept.low") == 0.70 and "skipped" in c.tuned


def test_benchmark_ignores_online_learned_thresholds(tmp_path, monkeypatch):
    from components import build_components
    from eval.baselines import build_systems

    learned = tmp_path / "thresholds.json"
    learned.write_text(json.dumps({"thresholds": {"low": 0.99, "medium": 0.99, "high": 0.99}}))
    monkeypatch.setenv("OPTIMIZER_THRESHOLDS_FILE", str(learned))
    cfg = load_config("mock")
    nr = build_systems(cfg, build_components(cfg, prefer_chroma=False), ["neuroroute"])["neuroroute"]
    assert nr.cfg.optimizer.load_learned is False and nr.nr.cfg.thresholds.accept["low"] == 0.70
    assert nr.fingerprint()["gates"] == {k: get_param(cfg, k) for k in TUNABLE}


def test_tune_uses_dev_only_and_improves_or_keeps_the_score(monkeypatch, tmp_path):
    import eval.run_benchmark as rb
    from components import build_components
    from eval.cache import ResultCache
    from scripts.tune import tune

    seen: set = set()
    orig = rb.run_benchmark

    def spy(cfg, items, *a, **k):
        seen.update(i["id"] for i in items)
        return orig(cfg, items, *a, **k)

    monkeypatch.setattr(rb, "run_benchmark", spy)
    cfg = load_config("mock", apply_tuning=False)
    dev = rb.load_dataset(split="dev", limit=12)
    res = tune(cfg, dev, build_components(cfg, prefer_chroma=False), ResultCache(tmp_path / "c"), passes=1,
               grid={"accept.low": [0.6, 0.9], "graph.rag_large_difficulty": [0.5]}, log=lambda *a: None)
    assert seen and seen <= set(load_split()["dev"])                        # never touched a test question
    assert res["score"] >= res["trace"][0]["score"] and set(res["params"]) == {"accept.low", "graph.rag_large_difficulty"}
