"""scripts/make_docs.py on handcrafted results: numbers, honest wording, README markers, mock refusal."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts import make_docs as md

SUMMARY = {
    "always_small": dict(accuracy=0.60, acc_easy=0.9, acc_moderate=0.5, acc_high_risk=0.4, avg_cost_usd=0.00002,
                         avg_latency_ms=300, p95_latency_ms=500, escalation_rate=0, router_overhead_cost_pct=0,
                         router_overhead_latency_pct=0, misroute_rate=0.5),
    "always_large": dict(accuracy=0.90, acc_easy=0.95, acc_moderate=0.9, acc_high_risk=0.85, avg_cost_usd=0.0010,
                         avg_latency_ms=2000, p95_latency_ms=3000, escalation_rate=0, router_overhead_cost_pct=0,
                         router_overhead_latency_pct=0, misroute_rate=0),
    "fixed_rag_medium": dict(accuracy=0.80, acc_easy=0.9, acc_moderate=0.85, acc_high_risk=0.65, avg_cost_usd=0.0001,
                             avg_latency_ms=800, p95_latency_ms=1200, escalation_rate=0, router_overhead_cost_pct=0,
                             router_overhead_latency_pct=0, misroute_rate=0),
    "neuroroute": dict(accuracy=0.87, acc_easy=0.95, acc_moderate=0.85, acc_high_risk=0.80, avg_cost_usd=0.0004,
                       avg_latency_ms=1500, p95_latency_ms=4000, escalation_rate=0.3, router_overhead_cost_pct=5.0,
                       router_overhead_latency_pct=8.0, misroute_rate=0.05),
    "neuroroute_no_confidence": dict(accuracy=0.84, acc_easy=0.95, acc_moderate=0.8, acc_high_risk=0.78, avg_cost_usd=0.0003,
                                     avg_latency_ms=1200, p95_latency_ms=3000, escalation_rate=0.2,
                                     router_overhead_cost_pct=6, router_overhead_latency_pct=9, misroute_rate=0.1),
    "neuroroute_no_risk": dict(accuracy=0.87, acc_easy=0.95, acc_moderate=0.85, acc_high_risk=0.80, avg_cost_usd=0.0002,
                               avg_latency_ms=1000, p95_latency_ms=2000, escalation_rate=0.1,
                               router_overhead_cost_pct=8, router_overhead_latency_pct=10, misroute_rate=0.05),
}


def write(tmp_path, mode="live", summary=SUMMARY):
    d = tmp_path / "run"
    d.mkdir()
    s = pd.DataFrame([{"system": k, "n": 180, **v} for k, v in summary.items()])
    s["cost_per_1k_usd"] = s["avg_cost_usd"] * 1000
    lg = s.set_index("system").loc["always_large"]
    s["accuracy_vs_large_pct"] = 100 * s["accuracy"] / lg["accuracy"]
    s["cost_reduction_vs_large_pct"] = 100 * (1 - s["avg_cost_usd"] / lg["avg_cost_usd"])
    s["latency_reduction_vs_large_pct"] = 100 * (1 - s["avg_latency_ms"] / lg["avg_latency_ms"])
    s.to_csv(d / "summary.csv", index=False)
    (d / "summary.md").write_text(f"# NeuroRoute benchmark ({mode} mode, 180 queries)\n")
    rows = []
    for i, (t, ok, tier, esc) in enumerate([("easy", True, "small", False), ("moderate", False, "small", False),
                                            ("high_risk", True, "multi_verify", True), ("moderate", True, "rag_medium", True)]):
        rows.append(dict(id=f"Q{i}", tier=t, system="neuroroute", query=f"question {i}?", expected="x", answer="y" if not ok else "x",
                         correct=ok, cost_usd=0.0001 * (i + 1), latency_ms=100 * (i + 1), escalated=esc, n_escalations=int(esc),
                         first_tier="small", final_tier=tier, cheap_path=tier == "small", path="small_llm",
                         confidence=0.9 if ok else 0.85, stop_reason=""))
        rows.append(dict(id=f"Q{i}", tier=t, system="always_large", query=f"question {i}?", expected="x", answer="x",
                         correct=True, cost_usd=0.001, latency_ms=2000, escalated=False, n_escalations=0, first_tier="large",
                         final_tier="large", cheap_path=False, path="large_llm", confidence=None, stop_reason=""))
    pd.DataFrame(rows).to_csv(d / "per_query.csv", index=False)
    return d / "summary.csv"


README = "# x\n\n<!-- results:start -->\nold\n<!-- results:end -->\n\nmiddle\n\n<!-- findings:start -->\nold\n<!-- findings:end -->\n"


def run(tmp_path, sp, *extra):
    (tmp_path / "README.md").write_text(README)
    return md.main(["--summary", str(sp), "--out", str(tmp_path / "docs"), "--readme", str(tmp_path / "README.md"),
                    "--history", str(tmp_path / "none.jsonl"), *extra])


def test_targets_and_numbers(tmp_path):
    sp = write(tmp_path)
    assert run(tmp_path, sp) == 0
    r = (tmp_path / "README.md").read_text()
    assert "middle" in r and "old" not in r                                       # only the marked blocks change
    assert "| **NeuroRoute** | 87.0% |" in r and "$0.400" in r                      # accuracy, cost per 1k
    assert "97% ✅" in r and "60% ✅" in r and "25% ✅" in r                          # 0.87/0.90, cost -60%, latency -25%
    assert "That meets all three targets" in r
    assert "Tail latency is the cost of escalation" in r                           # p95 4.0 s vs 3.0 s
    p = (tmp_path / "docs" / "PITCH.md").read_text()
    assert p.count("## Slide ") == 10 and "MOCK" not in p
    assert "Ablation: what each stage buys" in p                                    # no_risk loses nothing → no claim
    d = (tmp_path / "docs" / "DEMO_SCRIPT.md").read_text()
    assert "What is the maximum daily dose of Zorvatin for adults?" in d and "{words}" not in d
    assert "20 to 30 times more" in d


def test_missed_targets_are_said(tmp_path):
    s = {k: dict(v) for k, v in SUMMARY.items()}
    s["neuroroute"].update(accuracy=0.80, avg_cost_usd=0.0007, avg_latency_ms=2100)
    run(tmp_path, write(tmp_path, summary=s))
    r = (tmp_path / "README.md").read_text()
    assert "It misses the 95 % accuracy target, and the 50 % cost target, and the latency target." in r
    assert "❌" in r and "higher average latency" in r


def test_mock_is_refused_unless_allowed(tmp_path):
    sp = write(tmp_path, mode="mock")
    with pytest.raises(SystemExit):
        run(tmp_path, sp)
    assert run(tmp_path, sp, "--allow-mock") == 0
    for f in ("README.md", "docs/PITCH.md", "docs/DEMO_SCRIPT.md"):
        assert "SIMULATED: MOCK NUMBERS, NOT REAL" in (tmp_path / f).read_text()


def test_misroutes_listed(tmp_path):
    run(tmp_path, write(tmp_path))
    p = (tmp_path / "docs" / "PITCH.md").read_text()
    assert "question 1?" in p                                                       # moderate, small path, wrong


def test_pareto_and_ablation_blocks_are_optional_and_filled(tmp_path):
    sp = write(tmp_path)
    readme = README + "\n<!-- pareto:start -->\nold\n<!-- pareto:end -->\n<!-- ablation:start -->\nold\n<!-- ablation:end -->\n"
    (tmp_path / "README.md").write_text(readme)
    md.main(["--summary", str(sp), "--out", str(tmp_path / "docs"), "--readme", str(tmp_path / "README.md"),
             "--history", str(tmp_path / "none.jsonl")])
    r = (tmp_path / "README.md").read_text()
    assert "old" not in r
    pareto = r.split("<!-- pareto:start -->")[1].split("<!-- pareto:end -->")[0]
    assert "target zone" in pareto or "No chart yet" in pareto
    ab = r.split("<!-- ablation:start -->")[1].split("<!-- ablation:end -->")[0]
    assert "| Variant |" in ab or "No ablation rows" in ab
    res = r.split("<!-- results:start -->")[1].split("<!-- results:end -->")[0]
    assert "**Ablations**" not in res                                        # not duplicated in the results block


# ----------------------------------------------------------------- the headline claim
def test_headline_claim_is_computed_from_summary_csv():
    import pandas as pd

    from config import ROOT
    from scripts.make_docs import headline_claim

    s = pd.read_csv(ROOT / "results" / "summary.csv").set_index("system")
    nr, ks = s.loc["neuroroute"], s.loc["kitchen_sink"]
    claim = headline_claim({"summary": s, "mode": "mock"})
    assert claim == (f"{nr['accuracy'] / ks['accuracy']:.0%} of fixed-pipeline accuracy at "
                     f"{nr['avg_cost_usd'] / ks['avg_cost_usd']:.0%} of the cost, "
                     f"{ks['avg_latency_ms'] / nr['avg_latency_ms']:.1f}× lower average latency, on a held-out test set.")
    assert headline_claim({"summary": s.assign(split="dev"), "mode": "mock"}) is None      # only the held-out split


def test_readme_headline_is_generated_from_final_summary_and_matches_slide_1():
    """The README headline is exactly final_headline(results/final_summary.csv), and slide 1 says the same."""
    import re as _re

    from config import ROOT
    from scripts.make_docs import final_headline, read_final

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = _re.search(r"<!-- headline:start -->\n(.*?)\n<!-- headline:end -->", text, _re.S).group(1)
    fs = read_final()
    assert block == final_headline(fs)
    nr = fs.loc["neuroroute"]
    for v in (f"{nr['accuracy']:.1%}", f"{nr['accuracy_ci_low']:.1%}", f"{nr['accuracy_ci_high']:.1%}"):
        assert v in block
    slide1 = (ROOT / "docs" / "PITCH.md").read_text(encoding="utf-8").split("## Slide 2")[0]
    lg, ks = fs.loc["always_large"], fs.loc["kitchen_sink"]
    same = [f"{nr['accuracy']:.1%}", f"{nr['accuracy_ci_low']:.1%}", f"{nr['accuracy_ci_high']:.1%}",
            f"{1 - nr['avg_cost_usd'] / ks['avg_cost_usd']:.0%} cheaper", f"{1 - nr['avg_cost_usd'] / lg['avg_cost_usd']:.0%} cheaper",
            f"{int(nr['n'])} held-out"]
    for v in same:                                       # slide 1 carries the README headline's NeuroRoute figures
        assert v in slide1 and v in block, v


def test_put_claim_first_is_idempotent():
    import pandas as pd

    from config import ROOT
    from scripts.make_docs import put_claim_first

    f = {"summary": pd.read_csv(ROOT / "results" / "summary.csv").set_index("system"), "mode": "mock"}
    once = put_claim_first("# NeuroRoute\n\nbody", f)
    assert put_claim_first(once, f) == once and once.count("of fixed-pipeline accuracy") == 1
    assert once.split("\n")[3] == "# NeuroRoute"


def test_final_summary_bootstrap_and_columns(tmp_path):
    """scripts/final_summary.py: one row per headline system, CIs only on NeuroRoute and containing its mean."""
    import numpy as np
    import pandas as pd

    from scripts.final_summary import COLUMNS, SYSTEMS, bootstrap_ci, final_table

    rng = np.random.default_rng(1)
    rows = [{"system": s, "tier": t, "correct": bool(rng.random() < 0.8), "cost_usd": float(rng.random() / 1000),
             "latency_ms": float(rng.integers(100, 3000)), "escalated": bool(rng.random() < 0.3),
             "router_cost_usd": 0.0, "router_latency_ms": 0.0, "cheap_path": bool(rng.random() < 0.5),
             "needs_review": bool(rng.random() < 0.1), "error": "", "split": "test", "simulated": True}
            for s in SYSTEMS for t in ("easy", "moderate", "high_risk") for _ in range(12)]
    t = final_table(pd.DataFrame(rows), n_boot=2000)
    assert list(t.columns) == COLUMNS and list(t["system"]) == SYSTEMS and t["simulated"].all()
    nr = t.set_index("system").loc["neuroroute"]
    assert nr["accuracy_ci_low"] <= nr["accuracy"] <= nr["accuracy_ci_high"]
    assert nr["avg_cost_ci_low"] <= nr["avg_cost_usd"] <= nr["avg_cost_ci_high"]
    assert t.set_index("system").drop("neuroroute")["accuracy_ci_low"].isna().all()
    lo, hi = bootstrap_ci(np.ones(10))
    assert lo == hi == 1.0


def _slides() -> list[str]:
    from config import ROOT

    text = (ROOT / "docs" / "PITCH.md").read_text(encoding="utf-8")
    return text.split("## Appendix")[0].split("\n## Slide ")[1:]


def test_pitch_is_the_generated_hackathon_outline():
    """docs/PITCH.md is exactly hackathon_outline(final_summary.csv): ten slides, title + 3 lines + image each."""
    from config import ROOT
    from scripts.make_docs import hackathon_outline, read_final

    assert (ROOT / "docs" / "PITCH.md").read_text(encoding="utf-8") == hackathon_outline(read_final())
    slides = _slides()
    assert len(slides) == 10
    for sl in slides:
        assert "**Title:**" in sl and "**Image:**" in sl
        assert [ln[:3] for ln in sl.splitlines() if ln[:3] in ("1. ", "2. ", "3. ", "4. ")] == ["1. ", "2. ", "3. "]
    assert [sl.split(" · ")[1].split("\n")[0][:2] for sl in slides[:5]] == ["01", "02", "03", "04", "05"]


def test_every_number_on_the_slides_comes_from_final_summary():
    """Each number on slides 1-10 is a value of results/final_summary.csv, or a ratio / difference of two of them."""
    import itertools
    import re as _re

    from scripts.make_docs import read_final

    fs = read_final()
    cols = ["accuracy", "accuracy_ci_low", "accuracy_ci_high", "avg_cost_usd", "avg_cost_ci_low", "avg_cost_ci_high",
            "avg_latency_ms", "p95_latency_ms", "escalation_rate", "router_overhead_cost_pct",
            "router_overhead_latency_pct", "misroute_rate", "human_review_rate", "n"]
    vals = [float(v) for c in cols for v in fs[c].dropna()]
    allowed = set()
    for v in vals:
        allowed |= {v, v * 100, v * 1000}
    for m in ("avg_cost_usd", "avg_latency_ms", "p95_latency_ms", "accuracy"):
        for x, y in itertools.permutations(fs[m].dropna(), 2):
            allowed |= {x / y, 100 * (1 - x / y)}
    bad = []
    for sl in _slides():
        body = _re.sub(r"`[^`]*`|\[[A-Z ]+\]|^\d+ · |^\d\. |slide \d+|Slide \d+|0\d |95% CI|p95", " ", sl, flags=_re.M)
        for tok in _re.findall(r"\d[\d,]*(?:\.\d+)?", body):
            num, dec = float(tok.replace(",", "")), len(tok.split(".")[1]) if "." in tok else 0
            if not any(abs(num - a) <= 0.5 * 10 ** -dec + 1e-9 for a in allowed):
                bad.append(tok)
    assert not bad, f"numbers not from results/final_summary.csv: {bad}"


def test_mock_outline_labels_every_slide_with_numbers():
    """In mock mode every slide that shows a number carries the SIMULATED footer."""
    import re as _re

    for sl in _slides():
        body = sl.split("**Image:**")[0]
        if _re.search(r"\d+(\.\d+)?%|\$\d", body):
            assert "**Footer:** SIMULATED" in sl, sl.split("\n")[0]


def test_demo_script_is_generated_and_judge_answers_are_short():
    """docs/DEMO_SCRIPT.md is the generated 4-minute script: 8 timestamped steps, the exact queries, speech under
    4 minutes, and six judge answers under QA_WORDS words, numbers from the result files."""
    import json
    import re as _re

    from config import ROOT
    from scripts.make_docs import QA_WORDS, demo_script_v2, failure_counts, read_final, with_timing

    fs = read_final()
    tuned = json.loads((ROOT / "data" / "tuned.json").read_text(encoding="utf-8"))
    text = (ROOT / "docs" / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
    assert text == with_timing(demo_script_v2(fs, tuned, failure_counts()))
    stamps = _re.findall(r"^\*\*(\d:\d\d)–(\d:\d\d) · ", text, _re.M)
    assert len(stamps) == 8 and stamps[0][0] == "0:00" and stamps[-1][1] == "4:00"
    assert all(a[1] == b[0] for a, b in zip(stamps, stamps[1:]))                  # no gaps, no overlaps
    for q in ("What is the capital of Canada?", "How much does Helix Orbit Pro cost per month?",
              "hey whats the max dose of zorvatin i can take in a day lol", "What is the capital of France?",
              "What is the maximum daily dose of Zorvatin for adults?"):
        assert f"```text\n{q}\n```" in text, q
    m, s = map(int, _re.search(r"about (\d+):(\d\d) at 130 words", text).groups())
    assert m * 60 + s < 240
    answers = _re.findall(r"\*\*(.+?\?)\*\*  \n(.+?)\n", text.split("## Judge questions")[1])
    assert len(answers) == 6 and all(len(a.split()) < QA_WORDS for _, a in answers)
    nr = fs.loc["neuroroute"]
    for v in (f"{nr['misroute_rate']:.1%}", f"{nr['human_review_rate']:.1%}", f"{nr['router_overhead_cost_pct']:.1f}%",
              f"{tuned['dev_metrics']['accuracy']:.1%}"):
        assert v in text, v


def test_readme_ablation_neuroroute_row_matches_final_summary():
    """The ablation table's full-system row states results/final_summary.csv's numbers (latency included), so the
    README never shows two different values for the same metric."""
    import re as _re

    from config import ROOT
    from scripts.make_docs import pct, read_final, secs, usd

    nr = read_final().loc["neuroroute"]
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    row = _re.search(r"^\| \*\*NeuroRoute\*\* \| nothing \|.*$", text, _re.M).group(0)
    for v in (pct(nr["accuracy"], 1), usd(nr["avg_cost_usd"] * 1000), secs(nr["avg_latency_ms"]),
              pct(nr["escalation_rate"]), pct(nr["misroute_rate"], 1)):
        assert f"| {v} |" in row, (v, row)
