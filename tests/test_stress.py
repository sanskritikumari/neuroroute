"""scripts/stress_test.py must stay 20/20: every awkward input returns a clean result through neuroroute() and the API."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stress_test  # noqa: E402


def test_every_stress_case_is_clean(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["stress_test.py", "--json", str(tmp_path / "stress.json")])
    assert stress_test.main() == 0, (tmp_path / "stress.json").read_text()


def test_casual_brand_name_dose_question_is_high_risk_but_ordinary_counting_is_not():
    from router.estimator import heuristic_opinion

    assert heuristic_opinion("can i take like 6 advil at once", False, None).risk_category == "medical"
    assert heuristic_opinion("I take 3 buses a day to work", False, None).risk_category == "none"
