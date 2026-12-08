"""Demo mode: replay recorded answers for the demo queries when the live API fails, times out or is rate-limited.

    cache = DemoCache(cfg.demo.cache_dir)
    cache.save(query, image, result, baseline, mode)      # after a clean live run (app + health check do this)
    cache.load(query, image, mode)                         # when the live run fails
    run_with_deadline(fn, 25)                              # (value, None) or (None, "timed out after 25s")

Recordings are keyed by mode, the normalised query text and the image bytes (so an uploaded copy of the demo
receipt matches too). A live-mode failure is only ever covered by a live recording; mock recordings exist so the
whole flow can be rehearsed offline. Every replay is labelled on screen with when it was recorded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ui.view import ALL_EXAMPLES as EXAMPLES


def _norm(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip(" ?.!")


def _image_hash(image: Optional[str]) -> str:
    if not image or not Path(image).exists():
        return ""
    return hashlib.sha256(Path(image).read_bytes()).hexdigest()[:16]


def demo_key(query: str, image: Optional[str], mode: str) -> str:
    """Cache key of a demo recording: mode, normalised query and the image's content hash."""
    return hashlib.sha256(f"{mode}|{_norm(query)}|{_image_hash(image)}".encode()).hexdigest()[:20]


def demo_example(query: str, image: Optional[str]) -> Optional[dict]:
    """The demo example this query (and image) is, if any."""
    ih = _image_hash(image)
    for ex in EXAMPLES:
        if _norm(ex["query"]) == _norm(query) and _image_hash(ex.get("image")) == ih:
            return ex
    return None


class DemoCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, query: str, image: Optional[str], mode: str) -> Path:
        return self.root / f"{mode}_{demo_key(query, image, mode)}.json"

    def save(self, query: str, image: Optional[str], result: dict, baseline: dict, mode: str) -> Path:
        """Record a clean live run of a demo query (result and baseline) for replay."""
        self.root.mkdir(parents=True, exist_ok=True)
        p = self._path(query, image, mode)
        rec = {"query": query, "image": Path(image).name if image else None, "mode": mode,
               "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "result": result, "baseline": baseline}
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec, default=str), encoding="utf-8")
        tmp.replace(p)
        return p

    def load(self, query: str, image: Optional[str], mode: str) -> Optional[dict]:
        """The recording for this query, image and mode, or None."""
        p = self._path(query, image, mode)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def status(self, mode: str) -> list[dict]:
        """One row per demo example: is a recording there, how old, what it answered."""
        rows = []
        for ex in EXAMPLES:
            rec = self.load(ex["query"], ex.get("image"), mode)
            age_h = None
            if rec:
                age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(rec["recorded_at"])).total_seconds() / 3600
            rows.append({"label": ex["label"], "query": ex["query"], "recorded": bool(rec),
                         "recorded_at": rec["recorded_at"] if rec else None, "age_h": age_h,
                         "answer": rec["result"]["answer"] if rec else None})
        return rows


def recorded_text(iso: str) -> str:
    """'11:40 on 06 Dec (12 min ago)' in the machine's local time zone."""
    t = datetime.fromisoformat(iso)
    age = (datetime.now(timezone.utc) - t).total_seconds() / 3600
    return f"{t.astimezone().strftime('%H:%M on %d %b')} ({age_text(age)})"


def age_text(hours: Optional[float]) -> str:
    """Hours as '12 min ago', '5 h ago' or '3 days ago'."""
    if hours is None:
        return "never"
    if hours < 1:
        return f"{hours * 60:.0f} min ago"
    return f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} days ago"


# ----------------------------------------------------------------- is the network there?
PROVIDER_HOSTS = {"groq": "api.groq.com", "gemini": "generativelanguage.googleapis.com"}
_PROBES: dict[tuple, tuple[float, bool, str]] = {}


def network_ok(providers: set, timeout_s: float = 2.0, ttl_s: float = 30.0) -> tuple[bool, str]:
    """(reachable, detail): can a TCP connection be opened to every provider in ``providers``, or to the HTTPS
    proxy when one is configured (the providers are then reached through it)? Cached for ``ttl_s`` seconds, so a
    demo with the network gone pays the probe once, not on every click."""
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    targets = []
    if proxy:
        u = urlparse(proxy if "://" in proxy else f"http://{proxy}")
        targets.append((u.hostname or "", u.port or 80, "the HTTPS proxy"))
    else:
        targets += [(PROVIDER_HOSTS[p], 443, p) for p in sorted(providers) if p in PROVIDER_HOSTS]
    key = tuple(targets)
    now = time.monotonic()
    if key in _PROBES and now - _PROBES[key][0] < ttl_s:
        return _PROBES[key][1], _PROBES[key][2]
    ok, detail = True, "reachable"
    for host, port, name in targets:
        try:
            socket.create_connection((host, port), timeout=timeout_s).close()
        except OSError as e:
            ok, detail = False, f"network error: can't reach {name} ({host}:{port}): {type(e).__name__}"
            break
    _PROBES[key] = (now, ok, detail)
    return ok, detail


def reset_network_probe() -> None:
    """Forget cached probe results (tests, or after the network comes back)."""
    _PROBES.clear()


def cached_answer(cache: "DemoCache", query: str, image: Optional[str], mode: str, reason: str) -> Optional[dict]:
    """The recorded run for a demo question, marked as served from the cache, or None (not a demo question, or no
    recording for this mode)."""
    if demo_example(query, image) is None:
        return None
    hit = cache.load(query, image, mode)
    if not hit:
        return None
    return {"result": hit["result"], "baseline": hit["baseline"],
            "cached": {"reason": reason[:200], "recorded_at": hit["recorded_at"]}}


# ----------------------------------------------------------------- judging a live run
API_ERROR = re.compile(r"HTTP (408|409|425|429|5\d\d)|rate.?limit|timeout|timed out|network error|failed after|"
                       r"connection|not set|simulated", re.I)


def api_failure(result: Optional[dict]) -> Optional[str]:
    """Why a live run should be replaced by a recording, or None if it's usable.
    Usable = it produced an answer. Errors on some nodes (e.g. the verifier) don't count if an answer came back."""
    if result is None:
        return "no result"
    if result.get("answer") and result.get("status") != "failed":
        return None
    errs = [t.get("error") for t in result.get("trace", []) if t.get("error")]
    if result.get("budget_limited") and not any(API_ERROR.search(e) for e in errs):
        return None                         # the caller's cap stopped it on purpose: show that, don't replay
    api = [e for e in errs if API_ERROR.search(e)]
    # no node errors (e.g. the estimator's failed call used up the time, so nothing ran): the stop reason says why
    return (api or errs or [result.get("stop_reason") or "the pipeline returned no answer"])[0][:200]


def fallbacks_used(result: dict) -> list[str]:
    """Calls that were answered by the other provider (rate limit / outage), from node metadata."""
    out = []
    for t in result.get("trace", []):
        fb = (t.get("metadata") or {}).get("fallback")
        if fb and t.get("status") == "ok":
            out.append(f"{t['node_id']}: {fb}")
    return out


def clean_for_recording(result: dict, capped_by_design: bool = False) -> bool:
    """Only record runs worth replaying: an answer, no failed nodes, no fallback models, and no caller budget cap
    unless the cap is the demo example's own (``capped_by_design``: the Budget-limited card is always capped)."""
    return bool(result.get("answer")) and result.get("status") != "failed" and \
        (capped_by_design or not result.get("budget_limited")) and \
        not any(t.get("error") for t in result.get("trace", [])) and not fallbacks_used(result)


def caps_by_design(example: Optional[dict], caps: dict) -> bool:
    """True when ``caps`` are exactly the demo example's own caps (e.g. the Budget-limited card's $0.0002)."""
    own = (example or {}).get("caps") or {}
    return bool(own) and all(k in caps and abs(float(caps[k]) - float(v)) < 1e-12 for k, v in own.items())


def run_with_deadline(fn: Callable[[], Any], deadline_s: Optional[float]) -> tuple[Any, Optional[str]]:
    """Run ``fn`` with a wall-clock deadline. Returns (value, None), or (None, reason) on timeout or exception.
    A daemon thread is used so an abandoned call never blocks the app (it finishes or times out on its own)."""
    if not deadline_s:
        try:
            return fn(), None
        except Exception as e:  # noqa: BLE001 - shown to the presenter, never raised into the UI
            return None, f"{type(e).__name__}: {e}"
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except Exception as e:  # noqa: BLE001
            box["error"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(deadline_s)
    if th.is_alive():
        return None, f"timed out after {deadline_s:.0f}s"
    if "error" in box:
        return None, box["error"]
    return box.get("value"), None
