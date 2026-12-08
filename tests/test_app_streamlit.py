"""Run app.py under Streamlit's own test harness (``streamlit.testing.v1.AppTest``) and check it raises nothing.

Skipped when Streamlit is not installed, except in CI (REQUIRE_STREAMLIT=1), which installs it from requirements.txt. It runs in mock mode
(LLM_PROVIDER=mock), so no API keys or network are needed. The offline equivalents in test_app.py use a recording
stub instead, so app logic is covered either way.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

if os.getenv("REQUIRE_STREAMLIT") == "1":          # CI sets this, so a missing Streamlit fails instead of skipping
    import streamlit  # noqa: F401
else:
    pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.view import EXAMPLES  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """A fresh app session in mock mode, with demo mode on so a failure would replay rather than crash."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    app = AppTest.from_file(APP, default_timeout=90)
    app.run()
    return app


def _text(app: AppTest) -> str:
    """All markdown, caption and alert text rendered in the app, joined."""
    parts = [m.value for m in app.markdown] + [c.value for c in app.caption]
    parts += [e.value for e in (*app.info, *app.warning, *app.error, *app.success)]
    return "\n".join(str(p) for p in parts)


def test_first_load_has_no_exception_and_three_tabs(at: AppTest) -> None:
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]                    # depth-first: the Benchmark chart sub-tabs sit in between
    top = [lb for lb in labels if lb in ("🚀 Live Router", "📊 Benchmark", "🧾 Logs")]
    assert top == ["🚀 Live Router", "📊 Benchmark", "🧾 Logs"], labels
    assert "SIMULATED" in _text(at)


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e["label"] for e in EXAMPLES])
def test_every_example_runs_without_exception(at: AppTest, ex: dict) -> None:
    at.button(key=f"ex_{ex['label']}").click().run()
    assert not at.exception, at.exception
    out = _text(at)
    assert "nr-answer" in out or "Answer" in out
    assert "Running cost" in out                                   # the per-node cost / latency table
    assert "vs always-large" in out                                # the running savings meter


def test_high_risk_example_shows_red_escalated_banner(at: AppTest) -> None:
    med = next(e for e in EXAMPLES if e["label"].startswith("💊"))
    at.button(key=f"ex_{med['label']}").click().run()
    assert not at.exception, at.exception
    assert "nr-st-high_risk" in _text(at) and "ESCALATED" in _text(at)


def test_typed_query_and_route_button(at: AppTest) -> None:
    at.text_area(key="query").set_value("What is 17 * 23?").run()
    next(b for b in at.button if b.label == "Route it ✦").click().run()
    assert not at.exception, at.exception
    assert "Running cost" in _text(at)


def test_meter_accumulates_across_queries(at: AppTest) -> None:
    for ex in EXAMPLES[:2]:
        at.button(key=f"ex_{ex['label']}").click().run()
    assert not at.exception, at.exception
    assert "over 2 queries" in _text(at) and ("Saved" in _text(at) or "Spent" in _text(at))


# ----------------------------------------------------------------- Benchmark and Logs tabs
import json  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path(APP).parent


def _fresh(monkeypatch: pytest.MonkeyPatch, **env: str) -> AppTest:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    app = AppTest.from_file(APP, default_timeout=90)
    app.run()
    return app


def _tab(app: AppTest, label: str):
    return next(t for t in app.tabs if t.label == label)


def _clean(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def test_benchmark_tab_loads_summary_csv_and_every_png(at: AppTest) -> None:
    _clean(at)
    bench = _tab(at, "📊 Benchmark")
    table = bench.dataframe[0].value
    systems = set(pd.read_csv(ROOT / "results" / "summary.csv")["system"])
    assert systems == set(table.index) and {"Accuracy", "Cost / 1k", "p95 latency", "Human review"} <= set(table.columns)
    pngs = {p.name for p in (ROOT / "results").glob("*.png")}
    assert len(bench.get("imgs")) == len(pngs) >= 5
    assert {"Cost vs accuracy", "Calibration", "Ablation"} <= {t.label for t in bench.tabs}
    assert "of fixed-pipeline accuracy" in "\n".join(m.value for m in bench.markdown)


def test_benchmark_tab_without_any_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    app = _fresh(monkeypatch, RESULTS_DIR=str(tmp_path / "no-results"))
    _clean(app)
    assert any("No benchmark yet" in i.value for i in _tab(app, "📊 Benchmark").info)


def test_benchmark_tab_with_an_old_partial_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pd.DataFrame([{"system": "neuroroute", "accuracy": 0.9, "avg_latency_ms": 1200.0},
                  {"system": "always_large", "accuracy": 0.7, "avg_latency_ms": 2000.0}]).to_csv(
        tmp_path / "summary.csv", index=False)                  # no per_query.csv, no PNGs, few columns
    app = _fresh(monkeypatch, RESULTS_DIR=str(tmp_path))
    _clean(app)
    table = _tab(app, "📊 Benchmark").dataframe[0].value
    assert list(table.columns) == ["Accuracy", "Avg latency"] and len(table) == 2


def test_benchmark_tab_with_a_broken_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "summary.csv").write_text("nonsense,columns\n1,2\n")
    app = _fresh(monkeypatch, RESULTS_DIR=str(tmp_path))
    assert not app.exception
    assert any("no 'system' column" in w.value for w in _tab(app, "📊 Benchmark").warning)


def test_logs_tab_reads_runs_jsonl_after_a_query(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    app = _fresh(monkeypatch, RUNS_LOG=str(log))
    assert any("No logged queries yet" in i.value for i in _tab(app, "🧾 Logs").info)
    app.button(key=f"ex_{EXAMPLES[0]['label']}").click().run()
    _clean(app)
    assert log.exists() and len(log.read_text().strip().splitlines()) >= 1
    logs = _tab(app, "🧾 Logs")
    df = logs.dataframe[0].value
    assert EXAMPLES[0]["query"] in set(df["query"])
    assert {"needs_human_review", "budget_limited", "status"} <= set(df.columns)
    assert any(m.label == "Queries" and m.value == str(len(df)) for m in logs.metric)


def test_logs_tab_survives_cut_short_and_old_lines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    old = {"type": "run", "query_id": "q-old", "timestamp": 1.7e9, "query": "What is 2+2?", "answer": "4",
           "confidence": 0.9, "path": ["small_llm"], "escalated": False, "cost_usd": 0.0001, "latency_ms": 300,
           "models_used": ["small"]}                               # an older record: no status, review, budget...
    log.write_text(json.dumps(old) + "\n" + '{"type": "run", "query_id": "q-cut", "que' + "\n" + "[1, 2]\n")
    app = _fresh(monkeypatch, RUNS_LOG=str(log))
    _clean(app)
    logs = _tab(app, "🧾 Logs")
    assert any("2 line(s)" in w.value for w in logs.warning)
    assert list(logs.dataframe[0].value["query"]) == ["What is 2+2?"]


def test_logs_tab_draws_learned_thresholds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hist = tmp_path / "history.jsonl"
    rows = [{"update_id": i, "timestamp": 1.7e9 + i, "tier": t, "before": 0.9, "after": 0.88 - 0.01 * i, "target": 0.8,
             "n": 20, "unnecessary_escalations": 3, "confident_wrong": 0, "accuracy_cheap": 0.9, "loss_before": 1.0,
             "loss_after": 0.8} for i in range(1, 4) for t in ("low", "medium", "high")]
    hist.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    app = _fresh(monkeypatch, OPTIMIZER_HISTORY_FILE=str(hist))
    _clean(app)
    assert len(_tab(app, "🧾 Logs").get("imgs")) == 1


def test_whole_session_across_all_three_tabs(at: AppTest) -> None:
    """Route several examples, then type a query: no exception anywhere, every tab still drawn."""
    for ex in EXAMPLES[:3]:
        at.button(key=f"ex_{ex['label']}").click().run()
    at.text_area(key="query").set_value("What is the refund window for Helix Atlas Pro?").run()
    at.button[[b.label for b in at.button].index("Route it ✦")].click().run()
    _clean(at)
    assert [t.label for t in at.tabs if t.label in ("🚀 Live Router", "📊 Benchmark", "🧾 Logs")] == \
        ["🚀 Live Router", "📊 Benchmark", "🧾 Logs"]
    assert len(_tab(at, "🧾 Logs").dataframe[0].value) == 4
