"""Calculator component: exact arithmetic without eval().

Two steps:
  1. Expression extraction. A fast rule-based pass handles explicit maths
     ("(347 * 29) - 1204 / 4", "12 times 3 minus 6"). If that finds nothing, an
     LLM step (the configured "extractor" model, by default the small model)
     turns the word problem into a single expression.
  2. Safe evaluation. The expression is parsed with ``ast`` and only numbers,
     + - * / % ** (small exponents) and unary minus are allowed; anything else
     is rejected. Every intermediate value must be a finite real number of at
     most 1e15 in size (no inf, nan, complex results or 200-digit literals).

The rule pass is deliberately conservative: text that only looks like maths is
not computed. "2023-2024", "3-5 days", "555-1234" or "1920x1080" are ranges,
phone numbers and resolutions unless the question asks for a calculation
("What is 10-3?"); "1.5e3" is read as 1500, never as "3"; "15% of 80" is 12;
a "%" that is not "X % Y" or "X% of Y" is not treated as modulo.

``answer`` is the numeric result as a string. ``metadata`` has the expression,
which method extracted it ("rules" or "llm") and any error. Token and cost
fields cover the LLM step when it ran.
"""
from __future__ import annotations

import ast
import math
import operator
import re
import time
from typing import Optional

from config import CONFIG, Config

from .base import ComponentResult, Context, make_result, parse_json, with_timeout
from .prompts import EXTRACT_SYSTEM
from .providers import ProviderError, get_provider

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_WORDS = [(r"\bmultiplied by\b", "*"), (r"\btimes\b", "*"), (r"\bdivided by\b", "/"), (r"\bplus\b", "+"),
          (r"\bminus\b", "-"), (r"(?<=\d)\s*[x×]\s*(?=\d)", "*"), (r"÷", "/")]
MAX_ABS = 1e15


class UnsafeExpression(ValueError):
    pass


def _real(v: object) -> float:
    """``v`` if it is a finite real number no larger than MAX_ABS, else UnsafeExpression."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise UnsafeExpression(f"not a real number: {type(v).__name__}")     # e.g. (-8) ** 0.5 is complex
    if isinstance(v, float) and not math.isfinite(v):
        raise UnsafeExpression("not a finite number")
    if abs(v) > MAX_ABS:
        raise UnsafeExpression("number too large")
    return v


def safe_eval(expr: str) -> float:
    """Evaluate an arithmetic expression via the AST whitelist above. Raises UnsafeExpression (or SyntaxError,
    ZeroDivisionError) instead of ever returning inf, nan, a complex number or a value larger than MAX_ABS."""
    if len(expr) > 200:
        raise UnsafeExpression("expression too long")

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return _real(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _real(_OPS[type(n.op)](ev(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(right) > 10 or abs(left) > 1e6):
                raise UnsafeExpression("exponent too large")
            try:
                v = _OPS[type(n.op)](left, right)
            except OverflowError as e:
                raise UnsafeExpression("result too large") from e
            return _real(v)
        raise UnsafeExpression(f"disallowed syntax: {type(n).__name__}")

    return ev(ast.parse(expr.strip(), mode="eval"))


# a request to calculate, right before a compact "A-B" / "AxB": "what is 10-3", "calculate 7x8"
_COMPUTE_CUE = re.compile(r"(?:what is|what's|whats|calculate|compute|evaluate|work out|solve|how much is|"
                          r"how many is|equals?|=)\s*$")
_OP = r"(?:\*\*|[+\-*/%])"


def _sci(m: re.Match) -> str:
    """A number in scientific notation as plain digits ("1.5e3" -> "1500"); too large or small → "nan" (rejected)."""
    v = float(m.group(0))
    if not math.isfinite(v) or abs(v) > MAX_ABS or (v and abs(v) < 1e-12):
        return "nan"
    return repr(int(v)) if v == int(v) else repr(v)


def rule_extract(text: str) -> Optional[str]:
    """Longest explicit arithmetic expression in the text, or None (see the module docstring for what is not maths)."""
    s = text.lower()
    s = re.sub(r"(?<![\w.])\d+(?:\.\d+)?e[+-]?\d+\b", _sci, s)                 # 1.5e3 → 1500, before "e" splits it
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s+(?=\$?\d)", r"(\1/100)*", s)       # 15% of 80 → (15/100)*80
    for pat, rep in _WORDS:
        s = re.sub(pat, rep, s)
    s = s.replace(",", "").replace("$", "")
    best = None
    for m in re.finditer(r"[\d.\s+\-*/()%^]+", s):
        c = m.group(0).strip().rstrip(".").replace("^", "**")
        if not re.search(rf"\d\s*{_OP}\s*[-+]?\s*[(\d]", c):
            continue
        if re.search(r"%(?!\s*[\d(])", c):          # "20% + 5", "100 - 20%": a percent sign, not modulo
            continue
        if re.fullmatch(r"\d+(?:[-*]\d+)+", c):         # "2023-2024", "555-1234", "3-5", "1920*1080" (from 1920x1080)
            before = s[:m.start() + m.group(0).index(c[0])]
            if not _COMPUTE_CUE.search(before):
                continue
        try:
            ast.parse(c, mode="eval")                   # half an expression: leave it to the LLM extractor
        except SyntaxError:
            continue
        if best is None or len(c) > len(best):
            best = c
    return best


def fmt(v: float) -> str:
    """Format a number for answers: integers without decimals, others rounded to 6 significant digits."""
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.6f}".rstrip("0").rstrip(".")


class Calculator:
    name = "calculator"

    def __init__(self, cfg: Optional[Config] = None, use_llm: bool = True):
        self.cfg, self.use_llm = cfg or CONFIG, use_llm

    def run(self, query: str, context: Optional[Context] = None) -> ComponentResult:
        """Extract an arithmetic expression from the query (rules first, then the extractor LLM) and evaluate it safely."""
        t0 = time.perf_counter()
        t_in = t_out = 0
        cost, method, lp, llm_error, sim_ms = 0.0, "rules", None, None, 0.0
        expr = rule_extract(query)
        if expr is None and self.use_llm:
            spec = with_timeout(self.cfg.extractor, context)
            try:
                r = get_provider(spec, self.cfg).complete(spec, EXTRACT_SYSTEM, query)
                t_in, t_out, cost, lp = r.input_tokens, r.output_tokens, r.cost_usd, r.logprobs
                # mock and cached calls take ~no real time: report the call's (recorded) latency instead
                sim_ms = r.latency_ms if (r.simulated or r.cached) else 0.0
                cand = str(parse_json(r.text).get("expression") or "").strip()
                if cand:
                    expr, method = cand, "llm"
            except ProviderError as e:
                llm_error = str(e)
        if not expr:
            return make_result(self.name, "", (time.perf_counter() - t0) * 1000 + sim_ms, t_in, t_out, cost, lp,
                               expression=None, method=method, error=llm_error or "no arithmetic expression found")
        try:
            value = fmt(safe_eval(expr))
            return make_result(self.name, value, (time.perf_counter() - t0) * 1000 + sim_ms, t_in, t_out, cost, lp,
                               expression=expr, method=method, value=value)
        except (UnsafeExpression, SyntaxError, ArithmeticError, TypeError, ValueError) as e:
            return make_result(self.name, "", (time.perf_counter() - t0) * 1000 + sim_ms, t_in, t_out, cost, lp,
                               expression=expr, method=method, error=f"could not evaluate: {e}")
