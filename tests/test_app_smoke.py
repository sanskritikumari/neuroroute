"""Smoke run of app.py under Streamlit's AppTest: no exception and no error element on every screen a judge can reach.

Covers: first load, each of the six example cards, both budget sliders at their minimum and maximum (cap on, with a
query routed under each), the Benchmark tab with and without results files, and the Logs tab with a missing and an
empty log. Mock mode only (LLM_PROVIDER=mock): no keys, no network.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

if os.getenv("REQUIRE_STREAMLIT") == "1":
    import streamlit  # noqa: F401
else:
    pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.view import EXAMPLES  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ROOT = Path(APP).parent
TABS = ("🚀 Live Router", "📊 Benchmark", "🧾 Logs")


def _app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **env: str) -> AppTest:
    """A fresh session in mock mode, logging to tmp (so the repo's logs are untouched) unless env overrides it."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("RUNS_LOG", env.pop("RUNS_LOG", str(tmp_path / "runs.jsonl")))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    app = AppTest.from_file(APP, default_timeout=90)
    app.run()
    return app


def _clean(app: AppTest) -> None:
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert [t.label for t in app.tabs if t.label in TABS] == list(TABS)


def _tab(app: AppTest, label: str):
    return next(t for t in app.tabs if t.label == label)


def test_initial_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clean(_app(monkeypatch, tmp_path))


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e["label"] for e in EXAMPLES])
def test_each_example(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ex: dict) -> None:
    app = _app(monkeypatch, tmp_path)
    app.button(key=f"ex_{ex['label']}").click().run()
    _clean(app)


def test_six_examples_exist() -> None:
    assert len(EXAMPLES) == 6


@pytest.mark.parametrize("end", ["min", "max"])
def test_budget_sliders_at_ends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, end: str) -> None:
    app = _app(monkeypatch, tmp_path)
    app.toggle(key="cap_on").set_value(True).run()
    _clean(app)
    usd = app.select_slider(key="cap_usd")
    lat = app.slider(key="cap_s")
    steps = [float(o.lstrip("$")) for o in usd.options]                    # options are the "$…" labels
    usd.set_value(steps[0] if end == "min" else steps[-1])
    lat.set_value(lat.min if end == "min" else lat.max)
    app.run()
    _clean(app)
    assert app.select_slider(key="cap_usd").value == (steps[0] if end == "min" else steps[-1])
    assert app.slider(key="cap_s").value == (0.5 if end == "min" else 20.0)
    app.text_area(key="query").set_value("What is the maximum safe daily dose of acetaminophen for an adult?").run()
    next(b for b in app.button if b.label == "Route it ✦").click().run()
    _clean(app)


def test_benchmark_with_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert (ROOT / "results" / "summary.csv").exists()
    app = _app(monkeypatch, tmp_path, RESULTS_DIR=str(ROOT / "results"))
    _clean(app)
    bench = _tab(app, "📊 Benchmark")
    assert len(bench.dataframe) >= 1 and len(bench.get("imgs")) >= 5


def test_benchmark_without_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    app = _app(monkeypatch, tmp_path, RESULTS_DIR=str(tmp_path / "none"))
    _clean(app)
    assert any("No benchmark yet" in i.value for i in _tab(app, "📊 Benchmark").info)


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_logs_with_empty_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str) -> None:
    log = tmp_path / "logs" / "runs.jsonl"
    if state == "empty":
        log.parent.mkdir()
        log.write_text("")
    app = _app(monkeypatch, tmp_path, RUNS_LOG=str(log),
               OPTIMIZER_HISTORY_FILE=str(tmp_path / "no-history.jsonl"))
    _clean(app)
    logs = _tab(app, "🧾 Logs")
    assert any("No logged queries yet" in i.value for i in logs.info)
    assert not logs.warning
