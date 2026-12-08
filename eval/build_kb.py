"""Write the fictional private knowledge base (eval/kb_gen.py) to data/docs/ as Markdown, one file per document.

    python eval/build_kb.py            # (re)write data/docs/*.md; deterministic (seeded), so a rebuild is identical
    python eval/build_kb.py --check    # exit 1 if data/docs/ differs from what the generator produces

The eval set (eval/build_eval_dataset.py) and the synthetic routing set (eval/build_synthetic.py) are built from the
same generator, so run this first when regenerating everything (scripts/reproduce.sh does).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.kb_gen import KnowledgeBase  # noqa: E402

DOCS = ROOT / "data" / "docs"


def doc_files(seed: int | None = None) -> dict[str, str]:
    """File name → Markdown content for every generated document (``drug:x`` → ``drug-x.md``)."""
    kb = KnowledgeBase() if seed is None else KnowledgeBase(seed)
    return {d_id.replace(":", "-").replace(".", "-") + ".md": f"# {d.title}\n\n{d.text}\n" for d_id, d in kb.docs.items()}


def main(argv: list[str] | None = None) -> int:
    """Write (or with ``--check``, compare) data/docs; returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only compare; exit 1 on any difference")
    ap.add_argument("--out", type=Path, default=DOCS)
    a = ap.parse_args(argv)
    files = doc_files()
    existing = {p.name: p.read_text(encoding="utf-8") for p in a.out.glob("*.md")} if a.out.exists() else {}
    changed = sorted(n for n, t in files.items() if existing.get(n) != t)
    extra = sorted(set(existing) - set(files))
    if a.check:
        if changed or extra:
            print(f"data/docs differs from the generator: {len(changed)} changed/missing, {len(extra)} extra")
            return 1
        print(f"data/docs matches the generator ({len(files)} documents)")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    for name in changed:
        (a.out / name).write_text(files[name], encoding="utf-8")
    for name in extra:
        (a.out / name).unlink()
    print(f"knowledge base: {len(files)} documents in {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}"
          f" ({len(changed)} written, {len(extra)} removed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
