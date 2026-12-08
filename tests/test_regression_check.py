"""scripts/regression_check.py: the 5% accuracy / cost gate against results/baseline_summary.csv."""
import shutil

import pandas as pd
import pytest

from config import ROOT
from scripts import regression_check as RC

COLS = ["system", "n", "accuracy", "avg_cost_usd", "avg_latency_ms", "simulated", "split"]


def write(path, rows):
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return path


@pytest.fixture
def base(tmp_path):
    return write(tmp_path / "base.csv", [["neuroroute", 108, 0.9630, 0.0013320, 1352.0, True, "test"],
                                          ["always_large", 108, 0.6759, 0.0024241, 1908.0, True, "test"]])


def run(base, cur, *extra):
    return RC.main(["--baseline", str(base), "--current", str(cur), *extra])


def test_identical_passes(base, tmp_path):
    assert run(base, base) == 0


def test_small_changes_within_5_percent_pass(base, tmp_path):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.9630 * 0.96, 0.0013320 * 1.04, 3000.0, True, "test"]])
    assert run(base, cur) == 0                              # latency is reported, not gated


def test_accuracy_drop_over_5_percent_fails(base, tmp_path, capsys):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.9630 * 0.94, 0.0013320, 1352.0, True, "test"]])
    assert run(base, cur) == 1
    assert "accuracy dropped" in capsys.readouterr().out


def test_cost_rise_over_5_percent_fails(base, tmp_path, capsys):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.9630, 0.0013320 * 1.06, 1352.0, True, "test"]])
    assert run(base, cur) == 1
    assert "cost rose" in capsys.readouterr().out


def test_improvements_pass(base, tmp_path):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.99, 0.0005, 900.0, True, "test"]])
    assert run(base, cur) == 0


def test_only_neuroroute_is_gated_by_default_all_gates_every_system(base, tmp_path):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.9630, 0.0013320, 1352.0, True, "test"],
                                        ["always_large", 108, 0.50, 0.0024241, 1908.0, True, "test"]])
    assert run(base, cur) == 0
    assert run(base, cur, "--systems", "all") == 1


@pytest.mark.parametrize("row,why", [
    (["neuroroute", 50, 0.9630, 0.0013320, 1352.0, True, "test"], "questions"),
    (["neuroroute", 108, 0.9630, 0.0013320, 1352.0, True, "dev"], "split"),
    (["neuroroute", 108, 0.9630, 0.0013320, 1352.0, False, "test"], "simulated"),
    (["kitchen_sink", 108, 0.9630, 0.0013320, 1352.0, True, "test"], "not in the current"),
])
def test_different_experiments_are_not_compared(base, tmp_path, capsys, row, why):
    cur = write(tmp_path / "cur.csv", [row])
    assert run(base, cur) == 2
    assert why in capsys.readouterr().err


def test_missing_file_or_column_is_not_comparable(base, tmp_path):
    assert run(base, tmp_path / "nope.csv") == 2
    pd.DataFrame({"system": ["neuroroute"], "n": [108]}).to_csv(tmp_path / "bad.csv", index=False)
    assert run(base, tmp_path / "bad.csv") == 2


def test_job_summary_written(base, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    assert run(base, base) == 0
    assert "PASSED" in (tmp_path / "summary.md").read_text()


def test_update_copies_current_over_baseline(base, tmp_path):
    cur = write(tmp_path / "cur.csv", [["neuroroute", 108, 0.5, 0.1, 1.0, True, "test"]])
    assert run(base, cur, "--update") == 0
    assert pd.read_csv(base).equals(pd.read_csv(cur))


def test_committed_baseline_matches_committed_summary():
    """The repository's own baseline is comparable with its summary and passes for every system."""
    assert RC.main(["--baseline", str(ROOT / "results" / "baseline_summary.csv"),
                    "--current", str(ROOT / "results" / "summary.csv"), "--systems", "all"]) == 0
