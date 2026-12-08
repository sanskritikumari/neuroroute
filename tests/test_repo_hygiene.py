"""Guards against committing secrets: no API-key-shaped strings in source files, and .env.example ships blank keys."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "cache", "logs", ".venv", "venv", "benchmark"}
TEXT = {".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".json", ".jsonl", ".csv", ".ini", ".cfg", ".example", ""}
KEY_PATTERNS = re.compile(
    r"gsk_[A-Za-z0-9]{20,}"                      # Groq
    r"|AIza[0-9A-Za-z_-]{30,}"                   # Google / Gemini
    r"|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"     # OpenAI / Anthropic style
    r"|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def _files() -> list[Path]:
    """Text files that would be committed (approximately: everything outside the git-ignored runtime folders)."""
    out = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts[:-1]) & SKIP_DIRS) and p.name != ".env" \
                and (p.suffix in TEXT or p.name in {"Makefile", "LICENSE", ".gitignore"}):
            out.append(p)
    return out


def test_no_api_keys_in_source() -> None:
    hits = []
    for p in _files():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if KEY_PATTERNS.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    assert not hits, f"API-key-shaped strings found: {hits}"


def test_env_example_has_blank_keys() -> None:
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        m = re.search(rf"^{key}=(.*)$", env, re.M)
        assert m is not None and m.group(1).strip() == "", f"{key} must be blank in .env.example"


def test_gitignore_covers_secrets_and_runtime_data() -> None:
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for pattern in (".env", ".cache/", "cache/", "logs/"):
        assert pattern in lines, f".gitignore is missing {pattern}"
    assert not any("#" in ln and not ln.startswith("#") for ln in lines), "inline comments don't work in .gitignore"


# ----------------------------------------------------------------- the README a stranger reads first
def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    h = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return h.replace(" ", "-")


def test_readme_links_and_anchors_resolve() -> None:
    text = _readme()
    anchors = {_slug(h) for h in re.findall(r"^#+ (.+)$", text, re.M)}
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)\)|src=\"([^\"]+)\"", text):
        t = next(x for x in target if x)
        if t.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = t.partition("#")
        if path and not (ROOT / path).exists():
            bad.append(t)
        elif not path and anchor not in anchors:
            bad.append(t)
        elif path.endswith(".md") and anchor:
            other = (ROOT / path).read_text(encoding="utf-8")
            if anchor not in {_slug(h) for h in re.findall(r"^#+ (.+)$", other, re.M)}:
                bad.append(t)
    assert not bad, f"broken README links: {bad}"


def test_readme_has_every_required_section() -> None:
    """The README follows its fixed order: pitch, headline, GIF, try it, problem, architecture, how it works, results
    (table, Pareto, calibration, ablation), simulated vs real, limitations and failures, roadmap, structure, licence."""
    text = _readme()
    order = ["NeuroRoute answers each question", "<!-- headline:start -->", "neuroroute-live-router.gif",
             "## Try it in 30 seconds", "## The problem", "```mermaid", "## How it works", "## Results",
             "<!-- results:start -->", "<!-- pareto:start -->", "<!-- calibration:start -->", "<!-- ablation:start -->",
             "## What is simulated and what is real", "## Known limitations and failure analysis", "## Roadmap",
             "## Project structure", "## License"]
    at = [text.find(x) for x in order]
    assert all(i >= 0 for i in at), [x for x, i in zip(order, at) if i < 0]
    assert at == sorted(at), "README sections are out of order"
    assert text.index("SIMULATED") < text.index("## Try it in 30 seconds"), "the mock label must come before try-it"


def test_quick_start_is_three_commands_that_exist() -> None:
    """'Try it in 30 seconds' is the clone, then install and the dashboard in mock mode, and the targets exist."""
    block = re.search(r"## Try it in 30 seconds.*?```bash\n(.*?)```", _readme(), re.S).group(1)
    cmds = [ln for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert len(cmds) == 3 and cmds[0].startswith("git clone") and cmds[1].startswith("make install") \
        and cmds[2].startswith("make app") and "LLM_PROVIDER=mock" in cmds[2], cmds
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("install", "app", "test", "api", "regression"):
        assert re.search(rf"^{target}:", makefile, re.M), f"Makefile has no '{target}' target"
