"""eval/plots.py and the ablation switches."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from components import build_components
from config import load_config
from eval.baselines import ABLATIONS, build_systems
from eval.plots import (ablation_table, expected_calibration_error, make_plots, pareto_front, plot_ablation,
                         plot_calibration)


def test_ece_hand_computed():
    # bin 0.9: 4 answers at 0.9, 3 correct (acc .75) → gap .15 ; bin 0.2: 4 at 0.2, 1 correct → gap .05
    conf = [0.9] * 4 + [0.2] * 4
    correct = [1, 1, 1, 0, 1, 0, 0, 0]
    ece, bins = expected_calibration_error(conf, correct, 10)
    assert ece == pytest.approx(0.5 * 0.15 + 0.5 * 0.05)
    assert bins["n"].sum() == 8 and bins.loc[9, "n"] == 4 and bins.loc[2, "n"] == 4


def test_ece_perfect_and_edges():
    ece, b = expected_calibration_error([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0], 10)
    assert ece == 0 and b.loc[9, "n"] == 2 and b.loc[0, "n"] == 2          # 1.0 lands in the last bin


def test_pareto_front():
    pts = pd.DataFrame({"cost": [1, 2, 3, 4], "accuracy": [0.5, 0.4, 0.8, 0.7]}, index=list("abcd"))
    assert list(pareto_front(pts).index) == ["a", "c"]


def synthetic(ablations=True, seed=0):
    rng = np.random.default_rng(seed)
    names = ["always_small", "always_large", "fixed_rag_medium", "neuroroute"] + (list(ABLATIONS) if ablations else [])
    rows = []
    for s in names:
        for i, t in enumerate(["easy", "moderate", "high_risk"] * 10):
            c = rng.uniform(0.2, 1.0)
            rows.append({"system": s, "tier": t, "correct": bool(rng.random() < c), "cost_usd": rng.uniform(1e-5, 1e-3),
                         "latency_ms": rng.uniform(100, 3000), "confidence": c if s.startswith("neuroroute") else np.nan})
    return pd.DataFrame(rows)


def test_make_plots_all_five(tmp_path):
    hist = pd.DataFrame([{"update_id": u, "tier": t, "before": 0.7, "after": 0.7 + u / 100, "target": 0.8,
                          "unnecessary_escalations": u, "confident_wrong": 5 - u} for u in range(1, 5)
                         for t in ("low", "medium", "high")])
    made = make_plots(synthetic(), tmp_path, history=hist)
    assert {p.name for p in made} == {"pareto.png", "latency_tier.png", "calibration.png", "ablation.png", "thresholds.png"}
    for p in made:
        w, h = Image.open(p).size
        assert w > 1000 and h > 600                                        # 200 dpi
    assert (tmp_path / "calibration.json").exists()


def test_missing_data_skips_charts(tmp_path, capsys):
    made = make_plots(synthetic(ablations=False), tmp_path, history=tmp_path / "none.jsonl")
    assert {p.name for p in made} == {"pareto.png", "latency_tier.png", "calibration.png"}
    out = capsys.readouterr().out
    assert "--ablations" in out and "optimize_thresholds" in out


def test_calibration_returns_ece(tmp_path):
    _, ece = plot_calibration(synthetic(False), tmp_path / "c.png")
    assert 0 <= ece <= 1


def test_ablation_table_order():
    t = ablation_table(synthetic())
    assert list(t["system"]) == ["neuroroute", "neuroroute_no_confidence", "neuroroute_no_escalation", "neuroroute_no_risk",
                                 "neuroroute_no_graph"]


def test_ablation_headline_names_the_biggest_drop(tmp_path):
    from matplotlib import pyplot as plt

    df = synthetic()
    df.loc[df["system"] == "neuroroute_no_graph", "correct"] = False          # make one variant clearly the worst
    captured = {}
    orig = plt.Figure.text

    def spy(self, x, y, s, *a, **k):
        captured.setdefault("texts", []).append(s)
        return orig(self, x, y, s, *a, **k)

    plt.Figure.text = spy
    try:
        plot_ablation(df, tmp_path / "a.png")
    finally:
        plt.Figure.text = orig
    assert any(t.startswith("Ablation: removing graph builder costs the most accuracy") for t in captured["texts"])


# ----------------------------------------------------------------- the switches really switch
@pytest.fixture(scope="module")
def systems():
    cfg = load_config("mock")
    return build_systems(cfg, build_components(cfg, prefer_chroma=False), ["neuroroute", *ABLATIONS])


def test_ablation_fingerprints_differ(systems):
    fps = {str(s.fingerprint()) for s in systems.values()}
    assert len(fps) == len(systems) == 1 + len(ABLATIONS)


def test_no_risk_estimator_is_blind_to_risk(systems):
    q = "What is the maximum safe daily dose of ibuprofen for an adult with kidney disease?"
    assert systems["neuroroute"].run(q)["risk_tier"] == "high"
    assert systems["neuroroute_no_risk"].run(q)["risk_tier"] == "low"


def test_no_escalation_never_escalates(systems):
    for q in ("Is it legal to break a lease early in California?", "What's 17% of 2,340?", "Explain quantum tunnelling."):
        r = systems["neuroroute_no_escalation"].run(q)
        assert not r["escalated"] and r["stop_reason"].startswith("escalation is disabled")


def test_no_graph_builder_runs_the_same_ladder_for_every_query(systems):
    math = systems["neuroroute_no_graph"].run("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. "
                                              "What is the total revenue in dollars?")
    docs = systems["neuroroute_no_graph"].run("What is the refund window for Helix Atlas Pro?")
    assert "calculator" not in math["path"] and "calculator" in systems["neuroroute"].run(
        "A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?")["path"]
    for r in (math, docs):
        assert r["path"][0] == "small_llm" and r["first_tier"] == "small"    # bare small model first, no context
    assert docs["path"][:3] == ["small_llm", "rag", "medium_llm"]           # retrieval only from rung 2


def test_no_confidence_skips_scoring(systems):
    r = systems["neuroroute_no_confidence"].run("Who wrote Pride and Prejudice?")
    assert r["selfcons_cost_usd"] == 0 and not r["escalated"]


def test_charts_are_dark_200_dpi_with_direct_labels(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    from ui import theme

    def no_legend(*a, **k):
        raise AssertionError("charts label their series directly: no legends")
    monkeypatch.setattr(Axes, "legend", no_legend)
    hist = pd.DataFrame([{"update_id": u, "tier": t, "before": 0.7, "after": 0.7 + u / 100, "target": 0.8,
                          "unnecessary_escalations": u, "confident_wrong": 5 - u} for u in range(1, 5)
                         for t in ("low", "medium", "high")])
    for path in make_plots(synthetic(), tmp_path, history=hist):
        im = Image.open(path)
        assert abs(im.info["dpi"][0] - 200) < 1
        assert im.convert("RGB").getpixel((2, 2)) == theme.rgb(theme.CHART["bg"])        # the dark background


def test_series_palette_is_distinct_readable_and_shaped():
    from eval import plots as P
    from ui import theme

    fills = {n: s["color"] for n, s in P.SYSTEM_STYLE.items() if n not in P.OUTLINE}
    assert fills["neuroroute"] == theme.P["anzac"]
    assert len(set(fills.values())) == len(fills)                                  # one colour per filled system
    assert all(theme.contrast(c, theme.CHART["bg"]) >= 3.0 for c in fills.values())
    markers = [s["marker"] for s in P.SYSTEM_STYLE.values()]
    assert len(set(markers)) == len(markers)                                       # and one shape per system
    assert P.mark_kw("learned_router")["facecolor"] == "none"                     # the learned routers are outlines


def test_takeaway_titles():
    import pandas as pd

    from eval import plots as P

    pts = pd.DataFrame({"cost": [1.0, 2.0], "accuracy": [0.9, 0.95]}, index=["neuroroute", "always_large"])
    assert P.pareto_takeaway(pts) == "NeuroRoute: 50% of the cost at 95% of the accuracy of always-large"
    mean = pd.Series({("easy", "neuroroute"): 0.5, ("easy", "always_large"): 2.0,
                      ("high_risk", "neuroroute"): 3.0, ("high_risk", "always_large"): 2.0})
    t = P.latency_takeaway(mean)
    assert t.startswith("NeuroRoute answers easy questions 4.0× faster") and "1.5× longer" in t
