"""Pre-demo health check: API keys, the network, every model and component, the six demo queries, and the cache.

    python scripts/health_check.py                # full check (live if keys are set): ~20 small calls, a few cents
    python scripts/health_check.py --quick        # keys, network, models and components only (no demo queries)
    python scripts/health_check.py --mock         # offline rehearsal of the whole check
    python scripts/health_check.py --no-record    # don't refresh the demo cache
    python scripts/health_check.py --json results/healthcheck.json

Every line says PASS, WARN or FAIL; the API keys, the cache and each of the six demo queries are only ever PASS or
FAIL. The last line says whether DEMO_MODE=1 covers all six (each answers live, or has a recorded answer to fall
back on), so a demo with the network gone can be checked before it happens.

Checks, in order
    environment   Python version, required packages, streamlit, chromadb (else TF-IDF fallback), tesseract
    keys          GROQ_API_KEY / GEMINI_API_KEY for every provider a model role uses
    network       a TCP probe of each provider (or the HTTPS proxy); when it fails, the model pings and the live
                  demo runs are skipped (FAIL, not a 60-second wait) and the cache decides the demo
    models        one tiny JSON call to every distinct model (and each failover model): latency, and the reason in
                  plain words on failure (invalid key, unknown model, rate-limited, timeout). Groq's remaining
                  request / token quota is shown when the API reports it.
    failover      whether each provider has a usable fallback for rate limits
    components    RAG (index size + a known lookup), calculator (rules + LLM extraction), verifier, estimator, OCR
    demo          the six demo queries end to end through NeuroRoute with the demo deadline; the answer is checked
                  against the expected one. Clean, correct runs are recorded for demo-mode replay. (The extra
                  receipt-photo example is checked too, as an optional line.)
    cache         which demo queries have a recorded answer, and how old it is
    demo mode     per query: covered (live, or cached) or not, and the overall answer for DEMO_MODE=1

Exit code 0 when nothing failed (warnings allowed), 1 otherwise. The app's sidebar shows the last result.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT, Config, ModelSpec, load_config, sim_tag  # noqa: E402

OK, WARN, FAIL = "ok", "warn", "fail"
WORD = {OK: "PASS", WARN: "WARN", FAIL: "FAIL"}
ROLES = ("small", "medium", "large", "verifier", "estimator", "extractor", "judge")


@dataclass
class Check:
    group: str
    name: str
    status: str
    detail: str
    ms: Optional[float] = None


class Report:
    def __init__(self, verbose: bool = True):
        self.checks: list[Check] = []
        self.verbose = verbose
        self._group = ""

    def add(self, group: str, name: str, status: str, detail: str, ms: Optional[float] = None) -> Check:
        """Record (and print) one check."""
        c = Check(group, name, status, detail, round(ms, 1) if ms is not None else None)
        self.checks.append(c)
        if self.verbose:
            if group != self._group:
                print(f"\n{group.upper()}")
                self._group = group
            t = f"  {ms / 1000:5.1f}s" if ms is not None else "        "
            print(f"  {WORD[status]}  {name:<34}{t}  {detail}")
        return c

    @property
    def verdict(self) -> str:
        """READY, READY WITH WARNINGS or NOT READY."""
        s = {c.status for c in self.checks}
        return "NOT READY" if FAIL in s else "READY WITH WARNINGS" if WARN in s else "READY"

    def to_dict(self, cfg: Config) -> dict:
        """JSON-serialisable report."""
        return {"verdict": self.verdict, "mode": cfg.mode, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "counts": {k: sum(c.status == k for c in self.checks) for k in (OK, WARN, FAIL)},
                "checks": [asdict(c) for c in self.checks]}


def explain(err: str) -> str:
    """Provider errors in plain words."""
    e = err.lower()
    if "is not set" in e:
        return err
    if "http 401" in e or "http 403" in e or "api key not valid" in e or "invalid api key" in e:
        return "invalid or unauthorised API key"
    if "http 404" in e or "not found" in e or "does not exist" in e:
        return "model not found: check the *_MODEL setting in .env"
    if "network error" in e or "connection" in e or "name resolution" in e:   # before "rate": generateContent
        return "network error: no connection to the provider"
    if re.search(r"\b429\b|rate.?limit", e):
        return "rate-limited right now"
    if "timeout" in e or "timed out" in e:
        return "timed out"
    return err[:140]


# ----------------------------------------------------------------- checks
def check_environment(rep: Report) -> None:
    """Python version, required packages, streamlit, chromadb and tesseract."""
    v = sys.version_info
    rep.add("environment", "python", OK if v >= (3, 11) else WARN, f"{v.major}.{v.minor}.{v.micro}"
            + ("" if v >= (3, 11) else " (the project targets 3.11+)"))
    for pkg, need in (("requests", True), ("dotenv", True), ("pandas", True), ("numpy", True), ("matplotlib", True),
                      ("sklearn", True), ("streamlit", True), ("chromadb", False)):
        found = importlib.util.find_spec(pkg) is not None
        if found:
            rep.add("environment", pkg, OK, "installed")
        elif need:
            rep.add("environment", pkg, FAIL, "missing: pip install -r requirements.txt")
        else:
            rep.add("environment", pkg, WARN, "missing: retrieval uses the TF-IDF fallback")
    rep.add("environment", "tesseract (OCR)", OK if shutil.which("tesseract") else WARN,
            "installed" if shutil.which("tesseract") else "missing: the receipt example won't read the image "
                                                         "(apt install tesseract-ocr / brew install tesseract)")


def check_keys(rep: Report, cfg: Config) -> None:
    """An API key for every provider a model role uses."""
    if cfg.mode == "mock":
        rep.add("keys", "API keys", OK, "not needed: mock mode makes no API calls (run without --mock before a "
                                        "live demo)")
        return
    used = {cfg.spec(r).provider for r in ROLES}
    for prov, key in (("groq", cfg.groq_api_key), ("gemini", cfg.gemini_api_key)):
        roles = [r for r in ROLES if cfg.spec(r).provider == prov]
        if prov not in used:
            rep.add("keys", f"{prov.upper()}_API_KEY", OK,
                    ("set" if key else "not set") + " · used only as a failover target, not required")
        else:
            rep.add("keys", f"{prov.upper()}_API_KEY", OK if key else FAIL,
                    (f"set ({key[:4]}…{key[-3:]})" if key else "NOT SET") + f" · used by {', '.join(roles)}")


def check_network(rep: Report, cfg: Config) -> bool:
    """Can the providers (or the HTTPS proxy) be reached? Returns True in mock mode, which needs no network."""
    if cfg.mode == "mock":
        rep.add("network", "providers", OK, "not needed: mock mode makes no API calls")
        return True
    from ui.demo import network_ok, reset_network_probe

    reset_network_probe()
    t0 = time.perf_counter()
    ok, why = network_ok({cfg.spec(r).provider for r in ROLES}, cfg.demo.probe_timeout_s, ttl_s=0)
    rep.add("network", "providers", OK if ok else FAIL, "reachable" if ok else why,
            (time.perf_counter() - t0) * 1000)
    return ok


def ping(spec: ModelSpec, cfg: Config) -> tuple[str, str, float, dict]:
    """One tiny JSON call to a model: (status, detail, ms, rate-limit headers)."""
    from dataclasses import replace

    from components.providers import ProviderError, base_provider

    spec = replace(spec, timeout_s=min(spec.timeout_s, 20.0), max_output_tokens=64, request_logprobs=False)
    t0 = time.perf_counter()
    try:
        r = base_provider(spec, cfg).complete(spec, "You are a health check. Reply with JSON only.",
                                             'Return exactly {"ok": true}', json_mode=True)
    except ProviderError as e:
        return FAIL, explain(str(e)), (time.perf_counter() - t0) * 1000, {}
    ms = (time.perf_counter() - t0) * 1000
    rl = (r.raw or {}).get("_ratelimit", {})
    note = f"{r.input_tokens}+{r.output_tokens} tokens"
    status = OK if r.text.strip() else WARN
    req, tok = rl.get("x-ratelimit-remaining-requests"), rl.get("x-ratelimit-remaining-tokens")
    if req is not None:
        note += f" · quota left: {req} requests" + (f", {tok} tokens" if tok else "")
        try:
            if int(req) < 50:
                status, note = WARN, note + " (low: the demo may hit the rate limit)"
        except ValueError:
            pass
    if ms > spec.timeout_s * 1000 * 0.6:
        status, note = WARN, note + " (slow)"
    return status, note if r.text.strip() else "empty reply", ms, rl


def check_models(rep: Report, cfg: Config) -> None:
    """Ping every distinct model and each failover model."""
    from components.providers import fallback_spec

    seen: dict = {}
    for role in ROLES:
        s = cfg.spec(role)
        seen.setdefault((s.provider, s.model), (s, []))[1].append(role)
    for (prov, model), (spec, roles) in seen.items():
        st, note, ms, _ = ping(spec, cfg)
        rep.add("models", f"{prov}/{model}", st, f"{', '.join(roles)} · {note}", ms)
    done = set(seen)
    for (prov, model), (spec, roles) in list(seen.items()):
        fb = fallback_spec(spec, cfg)
        if fb is None or (fb.provider, fb.model) in done:
            continue
        done.add((fb.provider, fb.model))
        st, note, ms, _ = ping(fb, cfg)
        rep.add("models", f"{fb.provider}/{fb.model}", WARN if st == FAIL else st,
                f"failover target for {prov} · {note}", ms)


def check_failover(rep: Report, cfg: Config) -> None:
    """Whether each provider has a usable fallback for rate limits."""
    from components.providers import fallback_spec

    if not cfg.failover.enabled:
        rep.add("failover", "rate-limit failover", WARN, "disabled (FAILOVER_ENABLED=false)")
        return
    for prov in sorted({cfg.spec(r).provider for r in ROLES}):
        fb = fallback_spec(cfg.spec(next(r for r in ROLES if cfg.spec(r).provider == prov)), cfg)
        if fb:
            rep.add("failover", f"{prov} → {fb.provider}", OK,
                    f"on 429: cool-down ≥ {cfg.failover.cooldown_s:.0f}s, calls go to {fb.model}"
                    + (" · also on timeouts / 5xx" if cfg.failover.on_errors else ""))
        else:
            other = "GEMINI_API_KEY" if prov == "groq" else "GROQ_API_KEY"
            rep.add("failover", f"{prov} → (none)", WARN, f"no fallback: set {other} to survive a {prov} rate limit")


def check_components(rep: Report, cfg: Config, comps: dict, online: bool = True) -> None:
    """RAG (index + a known lookup), calculator (rules + LLM), verifier, estimator and OCR."""
    rag = comps["rag"]
    n = rag.index.count()
    rep.add("components", "rag index", OK if n else FAIL,
            f"{n} chunks · backend {rag.index.backend}" if n else "empty: no documents in data/docs")
    t0 = time.perf_counter()
    r = rag.run("What is the refund window for Helix Atlas Pro?", {})
    ch = r["metadata"].get("chunks") or []
    good = bool(ch) and "atlas-pro" in ch[0].get("source", "")
    rep.add("components", "rag lookup", OK if good else FAIL,
            f"top hit {ch[0]['source']} (similarity {ch[0]['similarity']:.2f})" if ch else "no chunks returned",
            (time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    r = comps["calculator"].run("What is 12 * 19 + 7 * 33?", {})
    rep.add("components", "calculator (rules)", OK if r["answer"] == "459" else FAIL,
            f"12*19+7*33 = {r['answer'] or r['metadata'].get('error')}", (time.perf_counter() - t0) * 1000)
    if not online:                                 # these three call a model: no network, no point waiting
        for name in ("calculator (LLM extraction)", "verifier", "estimator (LLM opinion)"):
            rep.add("components", name, FAIL, "not run: network unreachable")
    else:
        t0 = time.perf_counter()
        r = comps["calculator"].run("A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the revenue?", {})
        rep.add("components", "calculator (LLM extraction)", OK if r["answer"] == "459" else FAIL,
                f"{r['metadata'].get('expression', '?')} = {r['answer'] or explain(r['metadata'].get('error', ''))}",
                (time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        chunks = comps["rag"].run("What is the maximum daily dose of Zorvatin for adults?", {})["metadata"].get("chunks", [])
        r = comps["verifier"].run("What is the maximum daily dose of Zorvatin for adults?", {"answer": "150 mg", "chunks": chunks})
        err = r["metadata"].get("error")
        rep.add("components", "verifier", FAIL if err else OK if r["metadata"].get("verdict") == "correct" else WARN,
                explain(err) if err else f"verdict {r['metadata'].get('verdict')} ({r['metadata'].get('score', 0):.2f}) "
                                         "on a known-correct answer", (time.perf_counter() - t0) * 1000)
        from router.estimator import ComplexityEstimator

        t0 = time.perf_counter()
        e = ComplexityEstimator(cfg).estimate("What is the maximum daily dose of Zorvatin for adults?")
        rep.add("components", "estimator", WARN if e.llm_error else OK if e.risk_category == "medical" else WARN,
                f"LLM call failed ({explain(e.llm_error)}); heuristics only" if e.llm_error else
                f"medical query → risk {e.risk:.2f} ({e.risk_category}), source {e.source}", (time.perf_counter() - t0) * 1000)
    from ui.view import DEMO_IMAGE

    if "vision" in comps and shutil.which("tesseract") and DEMO_IMAGE.exists():
        t0 = time.perf_counter()
        r = comps["vision"].run("total?", {"image_path": str(DEMO_IMAGE)})
        rep.add("components", "OCR", OK if "19.93" in r["answer"] else FAIL,
                "read the demo receipt (TOTAL 19.93)" if "19.93" in r["answer"] else
                f"couldn't read the demo receipt: {r['metadata'].get('error') or r['answer'][:60]}",
                (time.perf_counter() - t0) * 1000)


def demo_examples() -> list[tuple[dict, bool]]:
    """(example, required): the six demo cards (required), then the extra receipt-photo example (optional)."""
    from ui.view import ALL_EXAMPLES, EXAMPLES

    return [(e, True) for e in EXAMPLES] + [(e, False) for e in ALL_EXAMPLES if e not in EXAMPLES]


def check_demo(rep: Report, cfg: Config, comps: dict, record: bool, deadline: float, online: bool = True) -> dict:
    """The demo queries end to end against their expected answers; records clean runs for demo-mode replay.
    Returns {label: True when it answered correctly live}."""
    from eval.scoring import is_correct
    from pipeline import NeuroRoute
    from ui.demo import DemoCache, api_failure, caps_by_design, clean_for_recording, fallbacks_used, run_with_deadline
    from ui.view import baseline_for

    cache, live_ok = DemoCache(cfg.demo.cache_dir), {}
    for ex, required in demo_examples():
        name = ex["label"] + ("" if required else " (extra)")
        bad = FAIL if required else WARN
        img = ex.get("image")
        if img and not shutil.which("tesseract"):
            rep.add("demo", name, bad, "skipped: tesseract not installed")
            continue
        if not online:
            rep.add("demo", name, bad, "not run: network unreachable")
            continue
        t0 = time.perf_counter()
        res, err = run_with_deadline(lambda: NeuroRoute(cfg, comps).run(ex["query"], image_path=img, log=False,
                                                                        **ex.get("caps", {})).to_dict(), deadline)
        ms = (time.perf_counter() - t0) * 1000
        fail = err or api_failure(res)
        if fail:
            rep.add("demo", name, bad, f"live run failed: {explain(fail)}", ms)
            continue
        right = is_correct(res["answer"], ex["expected"].split("|")[0], ex["expected"].split("|")[1:], ex["type"])
        path = " → ".join(s["tier"] for s in res["steps"])
        note = f"“{res['answer'][:40]}” · {path} · ${res['total_cost_usd']:.5f}"
        if not right:
            rep.add("demo", name, bad, f"unexpected answer {note} (expected {ex['expected']})", ms)
            continue
        fbs = fallbacks_used(res)
        if fbs:
            note += f" · used a fallback ({fbs[0].split(': ', 1)[-1][:60]})"
        if ms > deadline * 1000 * 0.6:
            note += f" · close to the {deadline:.0f}s demo deadline"
        if record and clean_for_recording(res, caps_by_design(ex, ex.get("caps", {}))):
            base = baseline_for(ex["query"], cfg, comps, live=True)
            cache.save(ex["query"], img, res, base, cfg.mode)
            note += " · recorded"
        live_ok[ex["label"]] = True
        rep.add("demo", name, OK, note, ms)
    return live_ok


def check_cache(rep: Report, cfg: Config) -> dict:
    """Which demo queries have a recorded answer for this mode, and how old it is. Returns {label: recorded}."""
    from ui.demo import DemoCache, age_text

    rows = {r["label"]: r for r in DemoCache(cfg.demo.cache_dir).status(cfg.mode)}
    have = {}
    for ex, required in demo_examples():
        row = rows.get(ex["label"])
        name = ex["label"] + ("" if required else " (extra)")
        if not row or not row["recorded"]:
            rep.add("cache", name, FAIL if required else WARN,
                    f"no recorded {cfg.mode} answer: DEMO_MODE can't cover a failure here (run this check while the "
                    "API works)")
            have[ex["label"]] = False
            continue
        stale = row["age_h"] > 72
        rep.add("cache", name, OK, f"recorded {age_text(row['age_h'])}: “{(row['answer'] or '')[:40]}”"
                + (" (over 3 days old: refresh it)" if stale else ""))
        have[ex["label"]] = True
    return have


def check_demo_mode(rep: Report, live_ok: dict, cached: dict, ran_live: bool, mode: str = "live") -> bool:
    """Per demo card: covered if it answers live or has a recording to fall back on. True when all six are."""
    from ui.view import EXAMPLES

    covered = 0
    for ex in EXAMPLES:
        run = "live" if mode == "live" else "when run (mock)"
        how = run if live_ok.get(ex["label"]) else "from the cache" if cached.get(ex["label"]) else None
        rep.add("demo mode", ex["label"], OK if how else FAIL,
                f"answers {how}" if how else "no live answer and nothing cached")
        covered += bool(how)
    ok = covered == len(EXAMPLES)
    detail = (f"{covered}/{len(EXAMPLES)} demo queries answer {'live' if mode == 'live' else 'when run'} or from the cache"
              + ("" if ran_live else " (live runs skipped)"))
    rep.add("demo mode", "DEMO_MODE=1 demo", OK if ok else FAIL, detail)
    return ok


def main(argv: Optional[list] = None) -> int:
    """Command line: run every check, print the verdict and write results/healthcheck.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="offline rehearsal with the simulated provider")
    ap.add_argument("--quick", action="store_true", help="skip the end-to-end demo queries")
    ap.add_argument("--no-record", action="store_true", help="don't refresh the demo replay cache")
    ap.add_argument("--deadline", type=float, default=None, help="per-query deadline (default: config demo deadline)")
    ap.add_argument("--json", default=str(ROOT / "results" / "healthcheck.json"))
    a = ap.parse_args(argv)

    cfg = load_config("mock" if a.mock else None)
    cfg.semantic_cache.enabled = False             # measure routing, not cache hits
    print(f"NeuroRoute health check · mode {cfg.mode}{sim_tag(cfg.mode)}")
    rep = Report()
    check_environment(rep)
    check_keys(rep, cfg)
    online = check_network(rep, cfg)
    if not online:
        rep.add("models", "model calls", FAIL, "not run: network unreachable")
    elif not any(c.status == FAIL and c.group == "keys" for c in rep.checks):
        check_models(rep, cfg)
    check_failover(rep, cfg)
    from components import build_components

    comps = build_components(cfg)
    check_components(rep, cfg, comps, online)
    live_ok = {} if a.quick else check_demo(rep, cfg, comps, record=not a.no_record,
                                           deadline=a.deadline or cfg.demo.deadline_s, online=online)
    cached = check_cache(rep, cfg)
    demo_ok = check_demo_mode(rep, live_ok, cached, ran_live=not a.quick and online, mode=cfg.mode)

    out = rep.to_dict(cfg)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    c = out["counts"]
    out["demo_mode_ready"] = demo_ok
    Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n{'=' * 60}\n{WORD[FAIL if c['fail'] else WARN if c['warn'] else OK]}  {out['verdict']}  ·  "
          f"{c['ok']} passed, {c['warn']} warnings, {c['fail']} failed  ·  saved to {a.json}")
    print(f"{WORD[OK if demo_ok else FAIL]}  DEMO_MODE=1 demo: "
          + ("every demo query answers live or from the cache" if demo_ok else "not covered: see the FAIL lines above"))
    if cfg.mode == "mock":
        print("Mock mode: this rehearses the check offline. Run it again without --mock before the demo.")
    return 1 if c["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
