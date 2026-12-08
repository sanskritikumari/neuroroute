"""Dev / test split of eval/dataset.json (40% / 60%), so tuning never sees the test questions.

    python eval/splits.py            # (re)write eval/splits.json and print the counts; deterministic

The split is stratified: within each tier (easy / moderate / high_risk) items are grouped by answer type and
whether they need the private docs; each group sends 40% of its items to dev (largest remainders round up, so each
tier is exactly 24 dev / 36 test), picked in a fixed seeded hash order. Dev and test have the same mix.

Protocol (README, "Evaluation protocol"): thresholds and routing gates are tuned on dev only
(scripts/tune.py → data/tuned.json); reported numbers come from test only (eval/run_benchmark.py defaults to it).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT  # noqa: E402

DATASET = ROOT / "eval" / "dataset.json"
SPLITS = ROOT / "eval" / "splits.json"
DEV_FRAC = 0.4
SEED = 13
SPLIT_NAMES = ("dev", "test", "all")


def _h(seed: int, s: str) -> str:
    return hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()


def make_split(items: list[dict], dev_frac: float = DEV_FRAC, seed: int = SEED) -> dict:
    """Per tier: each (answer type, needs docs) group gets floor(dev_frac x size) dev items, and the remaining dev
    places (to reach round(dev_frac x tier size)) go to the groups with the largest remainders. Within a group,
    items are picked in a fixed hash order."""
    dev, test = [], []
    tiers: dict = defaultdict(list)
    for it in items:
        tiers[it["tier"]].append(it)
    for tier in sorted(tiers):
        groups: dict = defaultdict(list)
        for it in tiers[tier]:
            groups[(it["answer_type"], bool(it["needs_docs"]))].append(it)
        keys = sorted(groups)
        want = round(dev_frac * len(tiers[tier]))
        quota = {k: math.floor(dev_frac * len(groups[k])) for k in keys}
        rest = sorted(keys, key=lambda k: (-(dev_frac * len(groups[k]) - quota[k]), _h(seed, str(k))))
        for k in rest[: want - sum(quota.values())]:
            quota[k] += 1
        for k in keys:
            g = sorted(groups[k], key=lambda it: _h(seed, it["id"]))
            dev += [it["id"] for it in g[: quota[k]]]
            test += [it["id"] for it in g[quota[k]:]]
    return {"seed": seed, "dev_frac": dev_frac, "dev": sorted(dev), "test": sorted(test)}


def load_split(path: Path = SPLITS) -> dict:
    """The committed dev / test split (eval/splits.json)."""
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `python eval/splits.py`")
    return json.loads(path.read_text(encoding="utf-8"))


def filter_split(items: list[dict], split: str, path: Path = SPLITS) -> list[dict]:
    """Only the items of one split: 'dev', 'test' or 'all'."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, not {split!r}")
    if split == "all":
        return items
    ids = set(load_split(path)[split])
    return [it for it in items if it["id"] in ids]


def counts(items: list[dict], ids: list[str]) -> dict:
    """Items per tier among ``ids``."""
    by_id = {it["id"]: it for it in items}
    out: dict = defaultdict(int)
    for i in ids:
        out[by_id[i]["tier"]] += 1
    return dict(sorted(out.items()))


def main() -> None:
    """Write eval/splits.json and print the counts."""
    items = json.loads(DATASET.read_text(encoding="utf-8"))
    sp = make_split(items)
    assert not set(sp["dev"]) & set(sp["test"]) and len(sp["dev"]) + len(sp["test"]) == len(items)
    sp["counts"] = {"dev": counts(items, sp["dev"]), "test": counts(items, sp["test"])}
    SPLITS.write_text(json.dumps(sp, indent=1), encoding="utf-8")
    print(f"dev {len(sp['dev'])} {sp['counts']['dev']} · test {len(sp['test'])} {sp['counts']['test']} -> {SPLITS}")


if __name__ == "__main__":
    main()
