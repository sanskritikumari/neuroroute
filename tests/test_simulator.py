"""LLM_PROVIDER=mock: the deterministic simulator and the SIMULATED labels."""
from __future__ import annotations

import json

import pytest

from components import build_components
from components.providers import MockProvider
from components.simulator import p_correct, reference, simulate_answer
from config import load_config, llm_provider_mode
from eval.scoring import is_correct


@pytest.fixture(scope="module")
def cfg():
    return load_config("mock")


# ----------------------------------------------------------------- LLM_PROVIDER
@pytest.mark.parametrize("env,keys,expected", [("mock", True, "mock"), ("live", False, "live"), ("auto", True, "live"),
                                               ("auto", False, "mock"), ("", False, "mock")])
def test_llm_provider(monkeypatch, env, keys, expected):
    monkeypatch.delenv("MODE", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", env)
    assert llm_provider_mode("k" if keys else "", "") == expected


def test_llm_provider_overrides_keys(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_real_looking")
    assert load_config().mode == "mock"


def test_bad_llm_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError):
        load_config()


# ----------------------------------------------------------------- the simulator
def test_deterministic(cfg):
    q = "What is the capital of Kenya?"
    assert simulate_answer("small", q, "", cfg.mock) == simulate_answer("small", q, "", cfg.mock)


def test_large_is_more_accurate_on_the_eval_set(cfg):
    items = json.load(open("eval/dataset.json"))
    acc = {}
    for role in ("small", "large"):
        ok = [is_correct(simulate_answer(role, it["query"], "", cfg.mock)[0], it["expected_answer"].split("|")[0],
                         it["expected_answer"].split("|")[1:], it["answer_type"]) for it in items if not it["needs_docs"]]
        acc[role] = sum(ok) / len(ok)
    assert acc["large"] > acc["small"] + 0.1, acc


def test_context_only_helps(cfg):
    q = "What is the refund window for Helix Atlas Pro?"
    ref = reference(q)
    ctx = "[source: prod-helix-atlas-pro.md | similarity 0.70]\nCustomers may request a full refund within 45 days."
    for role in ("small", "medium", "large"):
        assert p_correct(role, ref, ctx, cfg.mock) > p_correct(role, ref, "", cfg.mock)
    calc = reference("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?")
    assert p_correct("small", calc, "[calculator] 12*19+7*33 = 459", cfg.mock) == cfg.mock.calc_given


def test_unknown_question_falls_back(cfg):
    assert simulate_answer("small", "What colour is a flamingo's shadow on Mars?", "", cfg.mock) is None


def test_large_slower_and_pricier(cfg):
    p, sys_, user = MockProvider(cfg), "You are a precise assistant", "CONTEXT:\n(none)\n\nQUESTION: What is the capital of Kenya?"
    s, l = p.complete(cfg.small, sys_, user), p.complete(cfg.large, sys_, user)
    assert l.latency_ms > 3 * s.latency_ms and l.cost_usd > 10 * s.cost_usd and l.output_tokens > s.output_tokens
    assert s.simulated and l.simulated
    assert p.complete(cfg.small, sys_, user).latency_ms == s.latency_ms              # deterministic


def test_samples_cycle_through_fixed_seeds(cfg):
    from dataclasses import replace

    p = MockProvider(cfg)
    spec = replace(cfg.small, temperature=0.7)
    user = "CONTEXT:\n(none)\n\nQUESTION: All feps are toves. All toves are glims. Must every fep be a glim? Answer yes or no."
    n = cfg.confidence.n_samples
    a = [p.complete(spec, "You are a precise assistant", user).text for _ in range(n)]
    b = [p.complete(spec, "You are a precise assistant", user).text for _ in range(n)]
    assert a == b


# ----------------------------------------------------------------- labels
def test_result_and_log_are_marked(cfg, tmp_path):
    from logger import RunLogger
    from pipeline import NeuroRoute

    log = RunLogger(tmp_path / "runs.jsonl")
    r = NeuroRoute(cfg, build_components(cfg, prefer_chroma=False), logger=log).run("What is the capital of Kenya?")
    assert r.simulated
    assert log.dataframe()["simulated"].all()
    assert all(t["metadata"].get("simulated") for t in r.trace if t["component"].endswith("_llm"))


def test_benchmark_files_and_plots_are_marked(cfg, tmp_path):
    from eval.cache import ResultCache
    from eval.plots import make_plots
    from eval.run_benchmark import load_dataset, run_benchmark

    df = run_benchmark(cfg, load_dataset(limit=3), ["always_small", "neuroroute"], 1, ResultCache(tmp_path / "c"),
                       components=build_components(cfg, prefer_chroma=False))
    assert df["simulated"].all()
    import eval.plots as plots

    make_plots(df, tmp_path / "p")
    assert plots._SIMULATED


def test_app_shows_simulated(monkeypatch):
    import runpy
    import sys

    from config import ROOT
    from tests import st_stub as st

    st.reset()
    monkeypatch.setitem(sys.modules, "streamlit", st.module())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    st.CHOICES.update({"Mode": "mock"})
    st.CLICKS.update({"ex_🪜 Forced escalation"})
    st.run_app(ROOT / "app.py")
    out = st.texts()
    assert "SIMULATED MODE" in out and 'nr-st-simulated' in out
    dot = next(a for n, a, _ in st.CALLS if n == "graphviz_chart")
    assert "SIMULATED</b>" in dot and "⚠" in dot


def test_fresh_clone_without_keys_answers_in_mock_mode(monkeypatch, tmp_path):
    """A fresh clone: no .env, no keys, LLM_PROVIDER unset → the simulator answers and nothing reaches the network."""
    import components.providers as providers
    from components import build_components
    from pipeline import NeuroRoute

    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER", "MODE"):
        monkeypatch.delenv(k, raising=False)

    def no_network(*a, **k):
        raise AssertionError("a model call tried to use the network")

    monkeypatch.setattr(providers.requests, "post", no_network)
    c = load_config()
    c.log_path = tmp_path / "runs.jsonl"
    assert c.mode == "mock"
    r = NeuroRoute(c, build_components(c, prefer_chroma=False)).run("What is the capital of Kenya?", log=False)
    assert r.answer == "Nairobi" and r.simulated
