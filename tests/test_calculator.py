"""Calculator: correct arithmetic, word-problem extraction, and rejection of anything that isn't arithmetic."""
from __future__ import annotations

import pytest

from components.calculator import Calculator, UnsafeExpression, rule_extract, safe_eval
from config import load_config


@pytest.mark.parametrize("expr,value", [
    ("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("10 / 4", 2.5), ("7 % 3", 1), ("2 ** 10", 1024),
    ("-5 + 2", -3), ("+3 - -2", 5), ("1.5 * 4", 6.0), ("( 12 * 19 ) + ( 7 * 33 )", 459), ("0.1 + 0.2", 0.3),
])
def test_arithmetic(expr: str, value: float) -> None:
    assert safe_eval(expr) == pytest.approx(value)


UNSAFE = [
    "__import__('os')",                         # the classic: import a module and run commands
    "__import__('os').system('echo pwned')",
    "import os",                                # a statement, not an expression
    "open('/etc/passwd').read()",
    "exec('print(1)')", "eval('1+1')", "compile('1', 'x', 'eval')",
    "().__class__.__bases__[0].__subclasses__()",  # attribute walk to object's subclasses
    "(1).__class__", "x + 1",                   # names and attributes
    "lambda: 1", "[x for x in range(10)]", "{'a': 1}", "'a' * 5", "f'{1}'", "b'x'",
    "1 if True else 2", "True + 1", "1j * 2", "a := 5", "1; 2",
    "9 ** 9 ** 9", "2 ** 10000", "10 ** 100",   # resource exhaustion
    "1e308 * 10", "123456789 * 987654321 * 1000",
    "1 + " * 80 + "1",                          # over the length limit
    "7 // 2",                                   # floor division isn't on the whitelist (only + - * / % ** and signs)
]


@pytest.mark.parametrize("expr", UNSAFE)
def test_rejects_unsafe_input(expr: str) -> None:
    with pytest.raises((UnsafeExpression, SyntaxError)):
        safe_eval(expr)


def test_import_attempt_never_runs(tmp_path, monkeypatch) -> None:
    """Even a payload that would create a file leaves no trace: nothing is executed."""
    target = tmp_path / "pwned"
    with pytest.raises((UnsafeExpression, SyntaxError)):
        safe_eval(f"__import__('pathlib').Path({str(target)!r}).touch()")
    assert not target.exists()


def test_component_reports_unsafe_input_as_error_not_exception() -> None:
    r = Calculator(load_config("mock")).run("__import__('os').system('ls')")
    assert r["answer"] == "" and r["metadata"].get("error")


def test_division_by_zero_is_an_error_result() -> None:
    r = Calculator(load_config("mock")).run("What is 5 / 0?")
    assert r["answer"] == "" and r["metadata"].get("error")


@pytest.mark.parametrize("text,expr_value", [
    ("What is 784 times 63 minus 2440 divided by 8 plus 91?", 784 * 63 - 2440 / 8 + 91),
    ("Compute 12 * 19 + 7 * 33.", 459),
    ("What is (15 + 5) * 3?", 60),
])
def test_rule_extraction(text: str, expr_value: float) -> None:
    expr = rule_extract(text)
    assert expr is not None and safe_eval(expr) == pytest.approx(expr_value)


def test_word_problem_via_llm_extraction_mock() -> None:
    r = Calculator(load_config("mock")).run("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. "
                                            "What is the total revenue in dollars?")
    assert r["answer"] == "459" and r["metadata"]["method"] == "llm"


# ----------------------------------------------------------------- values the evaluator must never return
@pytest.mark.parametrize("expr", [
    "9" * 150,                     # a 150-digit literal: no operation, but still far over the size limit
    "1e999", "-1e999",             # inf
    "1e999 - 1e999",               # nan
    "1e300 * 1e300",               # overflows to inf
    "(-8) ** 0.5", "(-1) ** 0.5 * 2",   # complex results
])
def test_never_returns_inf_nan_complex_or_huge(expr: str) -> None:
    with pytest.raises(UnsafeExpression):
        safe_eval(expr)


def test_llm_extracted_infinity_is_an_error_result_not_a_crash(monkeypatch) -> None:
    from types import SimpleNamespace

    import components.calculator as C

    reply = SimpleNamespace(text='{"expression": "1e999"}', input_tokens=10, output_tokens=5, cost_usd=1e-6,
                            logprobs=None, simulated=True, cached=False, latency_ms=50.0)
    monkeypatch.setattr(C, "get_provider", lambda spec, cfg: SimpleNamespace(complete=lambda *a, **k: reply))
    r = Calculator(load_config("mock")).run("How big is the biggest number you know?")
    assert r["answer"] == "" and "could not evaluate" in r["metadata"]["error"]


# ----------------------------------------------------------------- what the rule pass must NOT compute
@pytest.mark.parametrize("text", [
    "What changed between the 2023-2024 policy and the old one?",   # a range of years, not 2023 minus 2024
    "What happened on 2024-05-01?",                                 # a date
    "Call 555-1234 for support",                                    # a phone number
    "Is the 3-5 day shipping window guaranteed?",                   # a range of days
    "Page 10-12 of the manual says what?",                          # a page range
    "My monitor is 1920x1080",                                      # a resolution
    "What is 20% + 5?", "What is 100 - 20%?",                        # percent signs, not modulo
    "What is 1e999 + 1?",                                           # never "999 + 1"
])
def test_text_that_only_looks_like_maths_is_not_computed(text: str) -> None:
    assert rule_extract(text) is None
    assert Calculator(load_config("mock"), use_llm=False).run(text)["answer"] == ""


@pytest.mark.parametrize("text,value", [
    ("What is 10-3?", "7"), ("Calculate 7x8", "56"),                 # compact forms are fine when asked to calculate
    ("What is 1.5e3 + 2?", "1502"),                                 # scientific notation read whole
    ("What is 15% of 80?", "12"), ("What is 12.5% of 200?", "25"),
    ("What is 5 - -3?", "8"), ("What is 2^3^2?", "512"), ("What is 7 % 3?", "1"),
    ("Compute 3,000 / 4", "750"),
])
def test_rule_extraction_edge_cases(text: str, value: str) -> None:
    assert Calculator(load_config("mock"), use_llm=False).run(text)["answer"] == value


def test_half_an_expression_is_left_to_the_llm_extractor() -> None:
    """'save 15% of it' has no number after 'of': the rules must not return a broken expression (which used to
    block the LLM extractor and end in an error)."""
    q = "You earn $60,000 a year and save 15% of it. How much do you save per month, in dollars?"
    assert rule_extract(q) is None
    assert Calculator(load_config("mock")).run(q)["metadata"]["method"] == "llm"
