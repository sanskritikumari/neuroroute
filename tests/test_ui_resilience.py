"""The dashboard never shows a raw traceback, validates input, shows which stage is running, times every run out,
keeps the SIMULATED badge on screen in mock mode, and resets the session on request."""
import json
import runpy
import sys
from pathlib import Path

import pytest

from config import ROOT, load_config
from tests import st_stub as st
from validation import validate_image, validate_query

APP = str(ROOT / "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    st.reset()
    monkeypatch.setitem(sys.modules, "streamlit", st.module())
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("APP_ERROR_LOG", str(tmp_path / "app_errors.log"))

    def run(clicks=(), **choices):
        st.CHOICES.update({"Mode": "mock", **choices})
        st.CLICKS.clear()
        st.CLICKS.update(clicks)
        st.CALLS.clear()
        st.run_app(APP)
        return st.texts()
    run.log = tmp_path / "app_errors.log"
    return run


# ----------------------------------------------------------------- input validation
@pytest.mark.parametrize("raw,problem", [
    ("", "Type a question first."), ("   \n ", "Type a question first."), (None, "isn't text"),
    (b"bytes", "isn't text"), ("x" * 2001, "the limit is 2,000"), ("?!?! 🙂🙂", "no letters or numbers"),
    ("ab\x00\x01\x02\x03\x04", "binary data")])
def test_bad_questions_are_refused_in_plain_words(raw, problem):
    text, why = validate_query(raw, 2000)
    assert text == "" and problem in why


@pytest.mark.parametrize("raw", ["What is 2+2?", "Qu'est-ce que c'est ?", "日本の首都は？", "  padded  ", "a\tb\nc"])
def test_good_questions_pass_cleaned(raw):
    text, why = validate_query(raw, 2000)
    assert why is None and text == raw.strip()


def test_images_must_open_and_fit(tmp_path):
    from PIL import Image

    good = tmp_path / "ok.png"
    Image.new("RGB", (10, 10)).save(good)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert validate_image(good) is None
    assert "isn't an image" in validate_image(bad) and "limit" in validate_image(good, max_bytes=10)


def test_app_refuses_an_empty_question_without_running(app):
    st.session_state["query"] = "   "
    out = app(clicks={"Route it ✦"})
    assert "Type a question first." in out and st.session_state["ledger"].n == 0
    st.session_state["query"] = "🙂🙂🙂"
    out = app(clicks={"Route it ✦"})
    assert "no letters or numbers" in out and st.session_state["ledger"].n == 0


def test_question_box_is_limited():
    src = Path(APP).read_text(encoding="utf-8")
    assert "max_chars=cfg.ui.max_query_chars" in src and load_config("mock").ui.max_query_chars == 2000


# ----------------------------------------------------------------- loading stages
def test_pipeline_reports_its_stages_in_order():
    from components import build_components
    from pipeline import NeuroRoute

    cfg = load_config("mock")
    seen = []
    NeuroRoute(cfg, build_components(cfg)).watch(seen.append).run("What is the capital of France?", log=False)
    stages = [e["stage"] for e in seen if e.get("type") == "stage"]
    assert stages[:4] == ["estimating", "building_graph", "executing", "checking_confidence"]
    assert stages.count("executing") >= 2                         # it escalated: a second attempt, checked again


def test_stage_indicator_names_the_running_stage():
    from ui.view import LiveRun, stage_html

    live = LiveRun(simulated=True)
    for s in ("estimating", "building_graph"):
        live.apply({"type": "stage", "stage": s})
    live.apply({"type": "stage", "stage": "executing", "step": 1, "tier": "rag_medium"})
    h = live.stages()
    assert 'role="status"' in h and "nr-spinner" in h and "Running: Executing (step 2: RAG + medium)" in h
    assert h.count("nr-stage-done") == 2 and "nr-stage-todo" in h
    assert "Checking confidence" in stage_html(None, set())


# ----------------------------------------------------------------- errors: logged, never shown raw
def test_a_crash_shows_a_friendly_message_logs_the_traceback_and_offers_retry(app, monkeypatch):
    import pipeline

    def boom(self, *a, **k):
        raise KeyError("internal detail")
    monkeypatch.setattr(pipeline.NeuroRoute, "run", boom)
    out = app(clicks={"ex_⚡ Easy fact"})
    assert "Something went wrong" in out and "reference" in out and "Traceback" not in out
    assert any(n == "button" and a == "↻ Retry" for n, a, _ in st.CALLS)
    rec = json.loads(app.log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["where"] == "pipeline.run" and "KeyError" in rec["traceback"] and rec["ref"] in out


def test_a_broken_tab_is_contained(app, monkeypatch):
    import pandas as pd

    def broken(*a, **k):
        raise ValueError("bad csv")
    monkeypatch.setattr(pd, "read_csv", broken)
    out = app()
    if not (ROOT / "results" / "summary.csv").exists():
        pytest.skip("no benchmark results in this checkout")
    assert "The Benchmark tab hit a problem" in out and "Traceback" not in out and "bad csv" not in out
    assert "cheapest path that is still confident" in out                 # the Live Router still works
    assert "ValueError: bad csv" in app.log.read_text(encoding="utf-8")


def test_streamlit_never_shows_error_details():
    from ui.theme import streamlit_config_toml

    assert 'showErrorDetails = "none"' in streamlit_config_toml()
    assert 'showErrorDetails = "none"' in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")


def test_provider_failures_say_provider_unavailable(app, monkeypatch):
    monkeypatch.setenv("FAILOVER_ENABLED", "true")
    out = app(clicks={"ex_⚡ Easy fact"}, **{"Rehearse a failure": "Groq rate-limited"})
    assert "provider unavailable, using the fallback provider" in out
    from ui.errors import friendly_failure

    assert friendly_failure("timed out after 90s") == "The model provider didn't answer in time (timed out after 90s)."


def test_every_run_has_a_deadline():
    src = Path(APP).read_text(encoding="utf-8")
    assert "float(cfg.ui.hard_timeout_s)" in src and load_config("mock").ui.hard_timeout_s > 0


# ----------------------------------------------------------------- SIMULATED badge, reset, caching
def test_simulated_badge_is_fixed_on_screen_in_mock_mode(app):
    out = app()
    assert 'class="nr-sim-fixed"' in out and "SIMULATED" in out
    css = (ROOT / "ui" / "styles.css").read_text(encoding="utf-8")
    assert ".nr-sim-fixed { position: fixed;" in css


def test_reset_clears_the_session(app):
    app(clicks={"ex_💰 Budget-limited"})
    assert st.session_state["ledger"].n == 1 and st.session_state["cap_on"]
    app(clicks={"reset_session"})
    assert st.session_state["ledger"].n == 0 and st.session_state["last"] is None and not st.session_state["cap_on"]


def test_models_load_once_and_file_reads_are_cached():
    src = Path(APP).read_text(encoding="utf-8")
    assert '@st.cache_resource(show_spinner="Loading models and documents…")' in src
    for fn in ("read_csv_cached", "runs_frame_cached", "thresholds_png_cached", "chart_bytes_cached"):
        assert f"def {fn}(" in src
    assert "_stamp" not in src                     # st.cache_data ignores _-prefixed args: the version must count
