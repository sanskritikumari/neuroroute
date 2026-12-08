"""Keep tests away from the real logs, learned thresholds and demo cache, and from each other's provider state."""
import os
import tempfile

import pytest


def pytest_configure(config):
    """Before any module builds its config: the LLM disk cache is off in tests (a recorded reply would hide the
    provider behaviour a test fakes), and never touches the project's cache file. tests/test_llm_cache.py turns
    it on explicitly."""
    os.environ["LLM_CACHE"] = "false"
    os.environ["TUNED_FILE"] = os.path.join(tempfile.gettempdir(), "nr-no-tuned-file.json")   # tests use defaults
    os.environ["SEMANTIC_CACHE"] = "false"         # tests that want it turn it on (repeat queries would hit it)
    os.environ["DEMO_ANIMATE"] = "false"           # no paced graph animation in tests
    os.environ["TIER_COSTS_FILE"] = os.path.join(tempfile.gettempdir(), "nr-no-tier-costs.json")  # planning estimates
    os.environ["LLM_CACHE_PATH"] = os.path.join(tempfile.mkdtemp(prefix="nr-llmcache-"), "llm_calls.sqlite")


@pytest.fixture(autouse=True)
def _isolate_files(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIMIZER_THRESHOLDS_FILE", str(tmp_path / "thresholds.json"))
    monkeypatch.setenv("OPTIMIZER_HISTORY_FILE", str(tmp_path / "thresholds_history.jsonl"))
    monkeypatch.setenv("RUNS_LOG", str(tmp_path / "runs.jsonl"))
    monkeypatch.setenv("DEMO_CACHE_DIR", str(tmp_path / "demo_cache"))
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "llm_calls.sqlite"))     # if a test turns the cache on
    # the provider tests fake HTTP and check retry behaviour; failover tests switch it on explicitly
    monkeypatch.setenv("FAILOVER_ENABLED", "false")
    from components import providers

    providers.reset_health()
    yield
    providers.reset_health()
