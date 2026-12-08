"""scripts/projection.py: mix-weighted cost per 1k, monthly savings and their arithmetic, break-even."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.projection import QUERY_MIX, break_even_high_risk, check_mix, main, parse_mix, project, report


def summary() -> pd.DataFrame:
    rows = {
        "always_large": dict(easy=2.0, moderate=2.0, high_risk=2.0, a=(1.0, 0.5, 0.5)),
        "kitchen_sink": dict(easy=3.0, moderate=3.0, high_risk=3.0, a=(1.0, 1.0, 0.8)),
        "neuroroute": dict(easy=0.2, moderate=0.4, high_risk=4.0, a=(1.0, 0.9, 0.9)),
    }
    out = []
    for s, r in rows.items():
        out.append({"system": s, "n": 90, "split": "test", "simulated": True,
                    "cost_per_1k_usd": (r["easy"] + r["moderate"] + r["high_risk"]) / 3,
                    **{f"cost_per_1k_{t}": r[t] for t in ("easy", "moderate", "high_risk")},
                    **{f"acc_{t}": v for t, v in zip(("easy", "moderate", "high_risk"), r["a"])}})
    return pd.DataFrame(out).set_index("system")


def test_weighted_cost_and_savings():
    p = project(summary(), {"easy": 0.5, "moderate": 0.3, "high_risk": 0.2}, [100_000, 1_000_000])
    assert p["cost"]["neuroroute"] == pytest.approx(0.5 * 0.2 + 0.3 * 0.4 + 0.2 * 4.0)      # 1.02
    assert p["savings"]["always_large"][1_000_000] == pytest.approx(1_000 * (2.0 - 1.02))   # $980 / month
    assert p["savings"]["kitchen_sink"][100_000] == pytest.approx(100 * (3.0 - 1.02))
    assert p["acc"]["neuroroute"] == pytest.approx(0.5 + 0.27 + 0.18)


def test_the_arithmetic_is_printed_and_reproduces():
    out = report(summary(), {"easy": 0.5, "moderate": 0.3, "high_risk": 0.2}, [1_000_000])
    assert "0.50 × $0.2000 + 0.30 × $0.4000 + 0.20 × $4.0000 = $1.0200" in out
    assert "$2.0000 − $1.0200 = $0.9800 per 1,000 queries" in out
    assert "1,000,000 / 1,000 × $0.9800 = $980 per month" in out
    assert out.startswith("SIMULATED")


def test_break_even_high_risk_share():
    # easy:moderate 5:3 -> NeuroRoute 0.275 vs 2.0 there (gain 1.725); high risk loses 2.0 -> 1.725 / 3.725
    be = break_even_high_risk(summary(), {"easy": 0.5, "moderate": 0.3, "high_risk": 0.2}, "always_large")
    assert be == pytest.approx(1.725 / 3.725)
    p = project(summary(), {"easy": 0.625 * (1 - be), "moderate": 0.375 * (1 - be), "high_risk": be}, [1000])
    assert p["cost"]["neuroroute"] == pytest.approx(p["cost"]["always_large"])            # really break-even


def test_mix_must_cover_every_tier_and_add_up_to_one():
    check_mix(QUERY_MIX)
    with pytest.raises(ValueError):
        check_mix({"easy": 0.5, "moderate": 0.5})
    with pytest.raises(ValueError):
        check_mix({"easy": 0.5, "moderate": 0.3, "high_risk": 0.3})
    assert parse_mix("easy=0.7,moderate=0.2,high_risk=0.1") == {"easy": 0.7, "moderate": 0.2, "high_risk": 0.1}


def test_benchmark_mix_reproduces_the_summary_average(tmp_path):
    from config import ROOT

    s = pd.read_csv(ROOT / "results" / "summary.csv").set_index("system")
    third = {t: 1 / 3 for t in ("easy", "moderate", "high_risk")}
    p = project(s, third, [1000])
    for sys_ in p["systems"]:                                  # the test split has a third of each tier
        assert p["cost"][sys_] == pytest.approx(s.loc[sys_, "cost_per_1k_usd"], rel=1e-9)


def test_command_line(capsys, tmp_path):
    p = tmp_path / "s.csv"
    summary().reset_index().to_csv(p, index=False)
    assert main(["--summary", str(p), "--mix", "easy=0.6,moderate=0.3,high_risk=0.1", "--volumes", "10000"]) == 0
    assert "10,000 queries/month" in capsys.readouterr().out
    assert main(["--summary", str(p), "--mix", "easy=1"]) == 2
    assert main(["--summary", str(tmp_path / "missing.csv")]) == 1
