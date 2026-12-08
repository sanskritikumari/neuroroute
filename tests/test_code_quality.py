"""Every public function and method has type hints on all parameters and its return, and a docstring."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"__pycache__", ".pytest_cache", "results", "logs", "data", "cache", "tests", ".github",
        ".git", ".venv", "venv", "env", "node_modules"}      # the virtualenv `make install` creates is not our code


def public_functions() -> list[tuple[str, ast.FunctionDef]]:
    """(location, node) for every public function / method outside the tests."""
    out = []
    for p in sorted(ROOT.rglob("*.py")):
        if SKIP & set(p.relative_to(ROOT).parts):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))

        def visit(node: ast.AST, cls: str = "") -> None:
            for n in ast.iter_child_nodes(node):
                if isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
                    visit(n, n.name + ".")
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                        (not n.name.startswith("_") or n.name == "__init__"):
                    out.append((f"{p.relative_to(ROOT)}:{n.lineno} {cls}{n.name}", n))
        visit(tree)
    return out


def test_public_functions_have_docstrings() -> None:
    missing = [loc for loc, n in public_functions() if n.name != "__init__" and not ast.get_docstring(n)]
    assert not missing, "missing docstrings:\n" + "\n".join(missing)


def test_public_functions_are_fully_annotated() -> None:
    bad = []
    for loc, n in public_functions():
        args = [a for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs if a.arg not in ("self", "cls")]
        args += [a for a in (n.args.vararg, n.args.kwarg) if a is not None]
        unannotated = [a.arg for a in args if a.annotation is None]
        if unannotated or (n.returns is None and n.name != "__init__"):
            bad.append(f"{loc} {unannotated}{' (return)' if n.returns is None and n.name != '__init__' else ''}")
    assert not bad, "missing type hints:\n" + "\n".join(bad)
