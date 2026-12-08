"""scripts/failure_analysis.py on a small mock benchmark."""
from __future__ import annotations

from components import build_components
from config import load_config
from eval.cache import ResultCache
from eval.run_benchmark import load_dataset, run_benchmark
from scripts.failure_analysis import GROUPS, analyse, render


def test_analysis_reproduces_and_groups(tmp_path):
    cfg = load_config("mock")
    df = run_benchmark(cfg, load_dataset(split="test", limit=30), ["neuroroute"], 2, ResultCache(tmp_path / "c"),
                       components=build_components(cfg, prefer_chroma=False))
    df["simulated"], df["split"] = True, "test"
    p = tmp_path / "per_query.csv"
    df.to_csv(p, index=False)
    a = analyse(p, top=15)                                  # raises if the re-run doesn't reproduce the answers
    assert len(a["worst"]) <= 15 and set(a["all"]["cause"]) <= set(GROUPS)
    assert set(a["all"]["kind"]) <= {"wrong & confident", "unnecessary escalation"}
    md = render(a)
    assert "SIMULATED" in md and "## The 15 worst" in md and md.count("### ") == len(GROUPS)
