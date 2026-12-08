"""A recording stand-in for streamlit, so app.py can be executed in tests without a browser.

Every call is appended to CALLS as (name, first_arg, kwargs). Control the script with:
    CHOICES[label] = value    what radio / selectbox / checkbox return for that label
    CLICKS = {labels}         buttons that count as pressed (their on_click callback runs, like Streamlit)
Anything not defined here is a no-op recorder.
"""
from __future__ import annotations

import contextlib
import types

CALLS: list = []
CHOICES: dict = {}
CLICKS: set = set()


class _State(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


session_state = _State()


def reset() -> None:
    _MEMO.clear()
    CALLS.clear()
    CHOICES.clear()
    CLICKS.clear()
    session_state.clear()


def _record(name):
    def f(*a, **k):
        CALLS.append((name, a[0] if a else None, k))
        return None
    return f


_MEMO: dict = {}


def cache_resource(*a, **k):
    """Like Streamlit's: one result per function and argument set, kept across reruns (the app script is re-executed
    each run, so results are keyed by the function's name; ``reset`` clears them, i.e. per test)."""
    def wrap(f):
        def cached(*args, **kwargs):
            key = (f.__qualname__, args, tuple(sorted(kwargs.items())))
            if key not in _MEMO:
                _MEMO[key] = f(*args, **kwargs)
            return _MEMO[key]
        return cached
    if a and callable(a[0]):
        return wrap(a[0])
    return wrap


cache_data = cache_resource


class _Ctx:
    """Context manager returned by columns / tabs / expander / sidebar; forwards element calls to the module."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return globals().get(name) or _record(name)


sidebar = _Ctx()


def empty():
    return _Ctx()


def container(*a, **k):
    return _Ctx()


def columns(spec, **k):
    n = spec if isinstance(spec, int) else len(spec)
    return [_Ctx() for _ in range(n)]


def tabs(names):
    CALLS.append(("tabs", list(names), {}))
    return [_Ctx() for _ in names]


def expander(*a, **k):
    return _Ctx()


def spinner(*a, **k):
    return contextlib.nullcontext()


def radio(label, options, index=0, **k):
    CALLS.append(("radio", label, k))
    return CHOICES.get(label, list(options)[index])


def selectbox(label, options, index=0, **k):
    CALLS.append(("selectbox", label, k))
    return CHOICES.get(label, list(options)[index])


def checkbox(label, value=False, **k):
    CALLS.append(("checkbox", label, k))
    return CHOICES.get(label, value)


_COLLECT = None          # run_app's first pass: callbacks of clicked buttons, fired before the rerun


def button(label, key=None, on_click=None, args=(), kwargs=None, **k):
    CALLS.append(("button", label, k))
    pressed = label in CLICKS or (key is not None and key in CLICKS)
    if _COLLECT is not None:                 # the page as it was when the user clicked: nothing is pressed yet
        if pressed and on_click:
            _COLLECT.append((on_click, args, kwargs or {}))
        return False
    if pressed and on_click and not _IN_RERUN:
        on_click(*args, **(kwargs or {}))
    return pressed


def _keyed(label, default, k):
    """A widget's value as Streamlit gives it: a test's CHOICES first, else the value under its session-state key
    (set by a callback or an earlier run), else the default; a keyed widget writes its value back."""
    key = k.get("key")
    v = CHOICES[label] if label in CHOICES else session_state[key] if key and key in session_state else default
    if key:
        session_state[key] = v
    return v


def toggle(label, value=False, **k):
    CALLS.append(("toggle", label, k))
    return _keyed(label, value, k)


def select_slider(label, options=(), value=None, **k):
    CALLS.append(("select_slider", label, k))
    return _keyed(label, value if value is not None else list(options)[0], k)


def slider(label, min_value=None, max_value=None, value=None, *a, **k):
    CALLS.append(("slider", label, k))
    return _keyed(label, value if value is not None else min_value, k)


def text_area(label, value="", key=None, **k):
    CALLS.append(("text_area", label, k))
    if key is not None:
        session_state.setdefault(key, value)
        return session_state[key]
    return value


def text_input(label, value="", **k):
    CALLS.append(("text_input", label, k))
    return value


def file_uploader(label, **k):
    CALLS.append(("file_uploader", label, k))
    return None


class RerunException(Exception):
    pass


def rerun():
    raise RerunException()


def __getattr__(name):            # PEP 562: any other st.* call is recorded and returns None
    return _record(name)


def texts() -> str:
    """Everything written with markdown/caption/info/... joined, for assertions."""
    return "\n".join(str(a) for n, a, _ in CALLS if isinstance(a, str))


def module() -> types.ModuleType:
    import sys

    return sys.modules[__name__]


_IN_RERUN = False


def run_app(path) -> None:
    """Run the app as Streamlit does for a click: the page as it was (nothing pressed), then the clicked buttons'
    callbacks, then the rerun in which the clicked buttons read as pressed. CALLS keeps only the rerun."""
    import runpy

    global _COLLECT, _IN_RERUN
    if CLICKS:
        _COLLECT = []
        try:
            runpy.run_path(str(path), run_name="__main__")
        finally:
            cbs, _COLLECT = _COLLECT, None
        for f, a, kw in cbs:
            f(*a, **kw)
        CALLS.clear()
        _IN_RERUN = True
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        _IN_RERUN = False
