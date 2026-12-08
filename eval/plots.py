"""Benchmark charts (matplotlib, 200-dpi PNGs on the dashboard's dark palette).

    python eval/plots.py                                   # reads results/benchmark/latest/per_query.csv
    python eval/plots.py --run results/benchmark/20261206-111548 --out results/plots
    python eval/run_benchmark.py --ablations --plots       # benchmark + ablations + every chart in one go

Charts
    1. pareto.png        cost vs accuracy for the four systems, Pareto frontier, and the project's target zone
                         (>= 95 % of always-large accuracy at <= 50 % of its cost)
    2. latency_tier.png  mean latency per tier and system: one row per system, one marker per tier (dot plot)
    3. calibration.png   NeuroRoute's final confidence (10 bins) vs actual accuracy, with the
                         expected calibration error (ECE) and how many answers fall in each bin
    4. ablation.png      full NeuroRoute vs without the confidence check / escalation / risk estimator / graph builder:
                         accuracy, high-risk accuracy and cost (needs ``run_benchmark.py --ablations``)
    5. thresholds.png    acceptance thresholds per risk tier over optimizer updates
                         (from config.optimizer.history_file; produced by scripts/optimize_thresholds.py)

Style (ui/theme.CHART): near-black background, almond-cream text, gridlines at low opacity. NeuroRoute is anzac;
the baselines take the palette's prairie sand / persian plum / tom thumb / blackcurrant, lifted in OKLCH so they read
on the dark page (validated with the dataviz palette checker: colour-blind and normal-vision separation, contrast).
Colour never works alone: every system also has its own marker shape (the learned routers are outlines), every
series is labelled directly instead of through a legend, and each title states the chart's takeaway.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter  # noqa: E402

if TYPE_CHECKING:
    from config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DPI = 200
from ui.theme import CHART, CHART_FONT as FONT, CHART_SPACE as SPACE, STATES, TIER_STATE, icon_path  # noqa: E402
# every colour, chart font size and title gap comes from ui/theme.py

INK, MUTED, GRID, BG = CHART["ink"], CHART["muted"], CHART["grid"], CHART["bg"]
FRONTIER = CHART["frontier"]         # reference lines: the frontier, the calibration diagonal, target-zone edges
OUTLINE = set(CHART["outline"])      # systems drawn as outline markers (no fill colour of their own)
ZONE = CHART["zone"]                 # target-zone fill: a light tint of the "cost saved" state (tom thumb)
RECESSIVE = CHART["recessive"]       # ablation variants: muted so "full" reads first

# fixed categorical order: colour follows the system, never its rank
SYSTEM_STYLE = {
    "always_small":     {"color": CHART["systems"]["always_small"], "marker": "o", "label": "Always small"},
    "always_large":     {"color": CHART["systems"]["always_large"], "marker": "s", "label": "Always large"},
    "fixed_rag_medium": {"color": CHART["systems"]["fixed_rag_medium"], "marker": "h", "label": "Fixed RAG + medium"},
    "fixed_rag_large":  {"color": CHART["systems"]["fixed_rag_large"], "marker": "^", "label": "Fixed RAG + large"},
    "kitchen_sink":     {"color": CHART["systems"]["kitchen_sink"], "marker": "P", "label": "Kitchen sink"},
    "neuroroute":       {"color": CHART["systems"]["neuroroute"], "marker": "*", "label": "NeuroRoute"},
    # the learned router (router/learned.py): almond-cream outlines, so they never compete with a fill colour
    "learned_router":   {"color": CHART["systems"]["learned_router"], "marker": "v", "label": "Learned router (one shot)"},
    "neuroroute_learned": {"color": CHART["systems"]["neuroroute_learned"], "marker": "D", "label": "Learned router + escalation"},
}


def mark_kw(name: str, size: float = 90, ring: float = 2.0) -> dict:
    """scatter() keywords for a system's marker: its fill and shape, or an outline for the OUTLINE systems."""
    st = SYSTEM_STYLE[name]
    if name in OUTLINE:
        return {"s": size, "marker": st["marker"], "facecolor": "none", "edgecolor": st["color"], "linewidth": 1.8}
    return {"s": size, "marker": st["marker"], "color": st["color"], "edgecolor": BG, "linewidth": ring}


SYSTEM_ORDER = list(SYSTEM_STYLE)
ABLATION_ORDER = [("neuroroute", "Full NeuroRoute"), ("neuroroute_no_confidence", "No confidence check"),
                  ("neuroroute_no_escalation", "No escalation"), ("neuroroute_no_risk", "No risk estimator"),
                  ("neuroroute_no_graph", "No graph builder")]
TIER_LABEL = {"easy": "Easy", "moderate": "Moderate", "high_risk": "High-risk"}
# risk tiers wear their state's colour and icon (docs/design_system.md): easy / low = cheap path (tom thumb, ⬇),
# moderate / medium = normal active (blackcurrant, ●), high risk = persian plum with a shield. Never colour alone:
# every tier is also drawn with its icon and named in text.
TIER_COLORS = dict(CHART["tiers"])
TIER_ICON = dict(CHART["tier_icon"])


def state_marker(ax: "plt.Axes", x: float, y: float, tier: str, size: float = 10,
                 transform: Optional[object] = None, zorder: int = 5) -> None:
    """The tier's state icon (down arrow, dot or shield) as a marker in the tier's colour, with a thin page ring."""
    ax.plot([x], [y], marker=icon_path(TIER_ICON[tier]), markersize=size, color=TIER_COLORS[tier],
            markeredgecolor=BG, markeredgewidth=0.6, linestyle="none", zorder=zorder, clip_on=False,
            transform=transform if transform is not None else ax.transData)


# ----------------------------------------------------------------- shared styling
def _rgba(c: str) -> tuple:
    """A colour with its own alpha as (rgb, alpha): matplotlib's grid applies rcParams' alpha over the colour's."""
    from matplotlib.colors import to_rgba

    r, g, b, a = to_rgba(c)
    return (r, g, b), a


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    rgb, a = _rgba(GRID)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(rgb)
        ax.spines[sp].set_alpha(min(1.0, a * 2.5))           # axis lines a little stronger than the gridlines
    ax.tick_params(colors=MUTED, labelsize=FONT["label"])
    ax.tick_params(color=(*rgb, min(1.0, a * 2.5)))
    if grid_axis:
        ax.grid(axis=grid_axis, color=rgb, alpha=a, linewidth=0.8)
    ax.set_axisbelow(True)


def _titles(fig, ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=FONT["headline"], color=INK, fontweight="bold",
                 pad=SPACE["title_pad"] + SPACE["line"] * subtitle.count("\n"))
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=FONT["annotation"], color=MUTED, va="bottom")


_SIMULATED = False          # set by make_plots: every chart from mock-mode results gets a SIMULATED watermark


def _save(fig, out: Union[str, Path]) -> Path:
    if _SIMULATED:
        r = fig.canvas.get_renderer()
        top = max([t.get_window_extent(r).transformed(fig.transFigure.inverted()).y1
                   for t in [*(x for ax in fig.axes for x in (ax.title, *ax.texts)), *fig.texts]
                   if t.get_text()] + [0.98])
        fig.text(0.995, top + 0.02, "SIMULATED · mock models, not real results", ha="right", va="bottom", fontsize=FONT["panel"],
                 fontweight="bold", color=CHART["on_simulated"],
                 bbox={"boxstyle": f"round,pad={SPACE['badge_pad']}", "fc": CHART["simulated"], "ec": CHART["simulated"]})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out


def _usd(x: float) -> str:
    return f"${x:,.2f}" if x >= 1 else f"${x:.3f}" if x >= 0.01 else f"${x:.4f}"


def _systems(df: pd.DataFrame) -> list[str]:
    return [s for s in SYSTEM_ORDER if s in set(df["system"])]


# ----------------------------------------------------------------- 1. Pareto
def pareto_front(points: pd.DataFrame) -> pd.DataFrame:
    """Rows not dominated by another row (cheaper-or-equal AND at-least-as-accurate, one strictly), cheapest first."""
    pts = points.sort_values(["cost", "accuracy"], ascending=[True, False])
    keep, best = [], -np.inf
    for i, r in pts.iterrows():
        if r["accuracy"] > best:
            keep.append(i)
            best = r["accuracy"]
    return pts.loc[keep]


def plot_pareto(df: pd.DataFrame, out: Union[str, Path], learned_curve: Optional[pd.DataFrame] = None) -> Path:
    """Cost per 1,000 queries (log x) vs accuracy, with the non-dominated frontier and the target zone.
    ``learned_curve`` (results/learned_router_curve.csv): the one-shot learned router at every λ, drawn as a dotted
    line through small markers, so the rule-based router can be compared with the learned one's whole curve."""
    g = df[df["system"].isin(SYSTEM_ORDER)].groupby("system")
    pts = pd.DataFrame({"cost": g["cost_usd"].mean() * 1000, "accuracy": g["correct"].mean()}).loc[_systems(df)]
    pts["cost"] = pts["cost"].clip(lower=1e-6)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    fig.patch.set_facecolor(BG)
    _style(ax, grid_axis="both")
    ax.set_xscale("log")
    lo, hi = pts["cost"].min() / 2.5, pts["cost"].max() * 9            # room on the right for stacked labels
    ax.set_xlim(lo, hi)
    ymax = min(1.0, max(0.25, pts["accuracy"].max() * 1.18 + 0.04))
    ymin = max(0.0, np.floor((pts["accuracy"].min() - 0.12) * 10) / 10)   # dots, not bars: no need to start at 0
    ax.set_ylim(ymin, ymax)

    if "always_large" in pts.index:                      # target: >= 95 % of its accuracy at <= 50 % of its cost
        L = pts.loc["always_large"]
        x_max, y_min = L["cost"] * 0.5, L["accuracy"] * 0.95
        y_min = max(y_min, ymin)
        ax.fill_between([lo, x_max], y_min, ymax, color=ZONE, zorder=0, linewidth=0)
        ax.plot([x_max, x_max], [y_min, ymax], color=FRONTIER, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        ax.plot([lo, x_max], [y_min, y_min], color=FRONTIER, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        ax.plot([lo * 1.22], [y_min + ymax * 0.024], marker=icon_path(STATES["saved"]["icon"]), markersize=8,
                color=CHART["tiers"]["easy"], linestyle="none", zorder=4)
        ax.text(lo * 1.36, y_min + ymax * 0.015,
                "cost saved: target zone, ≥ 95% of always-large accuracy at ≤ 50% of its cost",
                ha="left", va="bottom", fontsize=FONT["small"], color=INK)

    if learned_curve is not None and len(learned_curve) and "learned_router" in pts.index:
        lc = learned_curve.sort_values("cost_per_1k_usd")
        st = SYSTEM_STYLE["learned_router"]
        ax.plot(lc["cost_per_1k_usd"].clip(lower=lo), lc["accuracy"], color=st["color"], linewidth=1.2, alpha=0.8,
                linestyle=(0, (1, 2)), marker="o", markersize=3.5, markerfacecolor="none", zorder=3)
    front = pareto_front(pts)
    if len(front) > 1:
        ax.step(front["cost"], front["accuracy"], where="post", color=FRONTIER, linewidth=1.2,
                linestyle=(0, (4, 3)), zorder=2)
    for name, r in pts.iterrows():
        ax.scatter(r["cost"], r["accuracy"], zorder=4, **mark_kw(name, 340 if name == "neuroroute" else 100))
    _pareto_labels(fig, ax, pts, front)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _usd(v)))
    ax.set_xlabel("average cost per 1,000 queries (USD, log scale)  →  cheaper to the left", color=MUTED, fontsize=FONT["label"])
    ax.set_ylabel("accuracy", color=MUTED, fontsize=FONT["label"])
    curve_note = (" · dotted: learned router, λ swept"
                  if learned_curve is not None and len(learned_curve) and "learned_router" in pts.index else "")
    _titles(fig, ax, pareto_takeaway(pts),
            f"{int(df.groupby('system').size().max())} queries per system · up-and-left is better · "
            f"dashed: not beaten on both axes{curve_note}")
    return _save(fig, out)


def pareto_takeaway(pts: pd.DataFrame, reference: str = "always_large") -> str:
    """The Pareto chart's title: NeuroRoute's cost and accuracy as shares of the reference system's."""
    if "neuroroute" not in pts.index or reference not in pts.index:
        return "Cost vs accuracy: which systems are worth paying for"
    n, r = pts.loc["neuroroute"], pts.loc[reference]
    ref = SYSTEM_STYLE[reference]["label"].lower().replace(" ", "-")
    return (f"NeuroRoute: {n['cost'] / r['cost']:.0%} of the cost at {n['accuracy'] / r['accuracy']:.0%} "
            f"of the accuracy of {ref}")


def _pareto_labels(fig: plt.Figure, ax: plt.Axes, pts: pd.DataFrame, front: pd.DataFrame) -> None:
    """Direct labels that never overlap: the hero goes left (into the empty target zone), points whose label would sit
    on the frontier's flat run go below, and the rest stack on the right, pushed apart vertically with leader lines."""
    fig.canvas.draw()
    to_pt = lambda x, y: ax.transData.transform((x, y)) * 72 / fig.dpi          # noqa: E731  data -> points
    top_pt = (ax.transAxes.transform((0, 1)) * 72 / fig.dpi)[1]
    line_h, gap = 8.5 * 1.25 * 2, 6.0                                            # two 8.5 pt lines + a gap
    right: list[tuple[float, str]] = []
    for name, r in pts.iterrows():
        st = SYSTEM_STYLE[name]
        hero = name == "neuroroute"
        text = f"{st['label']}{'  (frontier)' if name in front.index else ''}\n{r['accuracy']:.1%} · {_usd(r['cost'])} / 1k"
        kw = dict(textcoords="offset points", fontsize=FONT["annotation"], color=INK, linespacing=1.25, zorder=5,
                  fontweight="bold" if hero else "normal")
        if hero:
            ax.annotate(text, (r["cost"], r["accuracy"]), xytext=(-14, 0), ha="right", va="center", **kw)
        elif name in front.index and name != front.index[-1]:                   # the frontier runs flat to its right
            ax.annotate(text, (r["cost"], r["accuracy"]), xytext=(0, -12), ha="center", va="top", **kw)
        else:
            right.append((to_pt(r["cost"], r["accuracy"])[1], name))
    placed: list[float] = []                                                     # label centres, points, top-down
    column_x = max((to_pt(pts.loc[n, "cost"], pts.loc[n, "accuracy"])[0] for _, n in right), default=0.0) + 16
    xs = {name: to_pt(pts.loc[name, "cost"], pts.loc[name, "accuracy"])[0] for _, name in right}
    for y, name in sorted(right, key=lambda r: (r[0], -xs[r[1]]), reverse=True):
        # a point level with another point to its right: lift its label, so the leader line can't cross that marker
        level = any(abs(y2 - y) < 6 and xs[n2] > xs[name] for y2, n2 in right if n2 != name)
        want = min(y + (line_h * 0.6 if level else 0.0), top_pt - line_h / 2)
        if placed:
            want = min(want, placed[-1] - line_h - gap)
        placed.append(want)
        r, st = pts.loc[name], SYSTEM_STYLE[name]
        text = f"{st['label']}{'  (frontier)' if name in front.index else ''}\n{r['accuracy']:.1%} · {_usd(r['cost'])} / 1k"
        x_pt = to_pt(r["cost"], r["accuracy"])[0]
        dx = column_x - x_pt                                       # every right label starts in the same column
        moved = abs(want - y) > 2 or dx > 20
        ax.annotate(text, (r["cost"], r["accuracy"]), xytext=(dx, want - y), textcoords="offset points", ha="left",
                    va="center", fontsize=FONT["annotation"], color=INK, linespacing=1.25, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.7, shrinkA=0, shrinkB=6) if moved else None)


# ----------------------------------------------------------------- 2. latency per tier
def latency_takeaway(mean: pd.Series) -> str:
    """The latency chart's title: how NeuroRoute's mean latency compares with always-large on easy questions (and,
    when it is slower there, on high-risk ones)."""
    def get(t: str, s: str) -> float:
        return float(mean.get((t, s), np.nan))
    e_nr, e_al = get("easy", "neuroroute"), get("easy", "always_large")
    if np.isnan(e_nr) or np.isnan(e_al) or e_nr <= 0:
        return "Latency per tier: where the time goes"
    head = (f"NeuroRoute answers easy questions {e_al / e_nr:.1f}× faster than always-large" if e_al >= e_nr else
            f"NeuroRoute is {e_nr / e_al:.1f}× slower than always-large on easy questions")
    h_nr, h_al = get("high_risk", "neuroroute"), get("high_risk", "always_large")
    if not np.isnan(h_nr) and not np.isnan(h_al) and h_nr > h_al * 1.05:
        head += f"; high-risk ones take {h_nr / h_al:.1f}× longer for the verifier"
    return head


def plot_latency_by_tier(df: pd.DataFrame, out: Union[str, Path]) -> Path:
    """Dot plot: one row per system, one marker per tier at its mean latency (the tier's state shape and colour, a
    little apart vertically so equal values never hide each other), a thin line spanning the row's range. The
    NeuroRoute row carries the tier names and values as direct labels; no legend."""
    systems = _systems(df)
    tiers = [t for t in TIER_LABEL if t in set(df["tier"])]
    agg = df[df["system"].isin(systems)].groupby(["tier", "system"])["latency_ms"]
    mean = agg.mean() / 1000
    order = ["neuroroute"] + [s for s in systems if s != "neuroroute"]          # the hero on top
    fig, ax = plt.subplots(figsize=(8.8, 0.72 * len(order) + 1.6))
    fig.patch.set_facecolor(BG)
    _style(ax, grid_axis="x")
    dodge = {t: d for t, d in zip(tiers, np.linspace(0.26, -0.26, len(tiers)))}
    top = float(mean.max()) if len(mean) else 1.0
    for i, s in enumerate(order):
        y = len(order) - 1 - i
        vals = [mean.get((t, s), np.nan) for t in tiers]
        good = [v for v in vals if not np.isnan(v)]
        if good:
            ax.plot([min(good), max(good)], [y, y], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
        for t, v in zip(tiers, vals):
            if np.isnan(v):
                continue
            state_marker(ax, v, y + dodge[t], t, size=13 if s == "neuroroute" else 11, zorder=4)
            if s == "neuroroute":                                     # the key, read off the hero row
                ax.annotate(f"{TIER_LABEL[t].lower()} {v:.1f} s", (v, y + dodge[t]), xytext=(9, 0),
                            textcoords="offset points", va="center", fontsize=FONT["annotation"], color=INK, fontweight="bold")
    ax.set_yticks(range(len(order)), [SYSTEM_STYLE[s]["label"] for s in order][::-1], fontsize=FONT["panel"], color=INK)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "NeuroRoute":
            lab.set_fontweight("bold")
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, top * 1.28)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.set_xlabel("mean latency per query (seconds)  →  slower to the right", color=MUTED, fontsize=FONT["label"])
    ax.tick_params(axis="y", length=0)
    _titles(fig, ax, latency_takeaway(mean),
            "markers: ⬇ easy · ● moderate · shield = high-risk (shape and colour from the dashboard's states) · "
            f"{int(df.groupby(['system', 'tier']).size().min())}+ queries per marker")
    return _save(fig, out)


# ----------------------------------------------------------------- 3. calibration
def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    """ECE = Σ_b (n_b / N) · |accuracy_b − mean confidence_b| over equal-width bins on [0, 1]."""
    d = pd.DataFrame({"conf": np.clip(np.asarray(confidence, float), 0, 1), "correct": np.asarray(correct, float)})
    d = d.dropna()
    edges = np.linspace(0, 1, n_bins + 1)
    d["bin"] = np.minimum((d["conf"] * n_bins).astype(int), n_bins - 1)     # 1.0 goes in the last bin
    b = d.groupby("bin").agg(n=("conf", "size"), conf=("conf", "mean"), acc=("correct", "mean"))
    b = b.reindex(range(n_bins))
    b["lo"], b["hi"] = edges[:-1], edges[1:]
    b["n"] = b["n"].fillna(0).astype(int)
    N = int(b["n"].sum())
    ece = float(((b["n"] / N) * (b["acc"] - b["conf"]).abs()).sum()) if N else float("nan")
    return ece, b


def calibration_takeaway(label: str, d: pd.DataFrame, ece: float, high: float = 0.8) -> str:
    """The calibration chart's title: how often the system is right when it is confident, and the error's direction."""
    hi = d[d["confidence"] >= high]
    gap = float((d["correct"].astype(float) - d["confidence"]).mean()) if len(d) else 0.0
    lean = "well calibrated" if ece < 0.05 else "under-confident" if gap > 0 else "over-confident"
    if len(hi):
        return f"When {label} is ≥{high:.0%} confident it is right {hi['correct'].mean():.0%} of the time ({lean})"
    return f"{label}'s confidence is {lean} (calibration error {ece:.2f})"


def plot_calibration(df: pd.DataFrame, out: Union[str, Path], system: str = "neuroroute",
                     n_bins: int = 10) -> tuple[Path, float]:
    """Reliability diagram of a system's final confidence vs accuracy, with answers per bin; returns (path, ECE)."""
    d = df[(df["system"] == system)].dropna(subset=["confidence"])
    ece, b = expected_calibration_error(d["confidence"], d["correct"], n_bins)
    color = SYSTEM_STYLE.get(system, {"color": SYSTEM_STYLE["neuroroute"]["color"]})["color"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor(BG)
    _style(ax, grid_axis="both")
    _style(ax2)
    w = 1 / n_bins
    few = 5                                       # bins with fewer answers than this are drawn hollow: too few to read
    ax.plot([0, 1], [0, 1], color=FRONTIER, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.74, 0.69, "perfect calibration", ha="left", va="top", fontsize=FONT["small"], color=MUTED)
    ax.text(0.03, 0.97, "above the line: right more often than claimed (under-confident)", ha="left", va="top",
            fontsize=FONT["small"], color=MUTED)
    has = b[b["n"] > 0]
    # gap between what the system claimed and what it achieved, per bin (no line between bins: they are not a series)
    for _, r in has.iterrows():
        ax.plot([r["conf"], r["conf"]], [r["conf"], r["acc"]], color=color, linewidth=1.2,
                alpha=0.6 if r["n"] >= few else 0.3, zorder=2)
    big, small = has[has["n"] >= few], has[has["n"] < few]
    ax.scatter(big["conf"], big["acc"], s=np.clip(big["n"] * 4, 40, 320), color=color, edgecolor=BG,
               linewidth=1.8, zorder=4)
    ax.scatter(small["conf"], small["acc"], s=40, facecolor=BG, edgecolor=color, linewidth=1.4, alpha=0.8, zorder=4)
    for _, r in has.iterrows():
        strong = r["n"] >= few
        ax.annotate(f"{r['acc']:.0%}" + ("" if strong else f" (n={int(r['n'])})"), (r["conf"], r["acc"]),
                    xytext=(0, 10 if strong else 8), textcoords="offset points", ha="center",
                    fontsize=FONT["note"] if strong else FONT["tiny"], color=INK if strong else MUTED,
                    fontweight="bold" if strong else "normal")
    hi = d[d["confidence"] >= 0.8]
    if len(hi):
        ax.text(0.97, 0.06, f"confidence \u2265 0.8: {len(hi)} of {len(d)} answers,\n{hi['correct'].mean():.0%} of them correct",
                ha="right", va="bottom", fontsize=FONT["annotation"], color=INK, linespacing=1.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("actual accuracy in bin", color=MUTED, fontsize=FONT["label"])
    label = SYSTEM_STYLE.get(system, {"label": system})["label"]
    _titles(fig, ax, calibration_takeaway(label, d, ece),
            f"ECE = {ece:.3f} (0 = perfect) · {len(d)} answers, {n_bins} equal-width bins\n"
            f"dot size = answers in bin · hollow = fewer than {few} answers")
    ax2.bar(b["lo"] + w / 2, b["n"], width=w * 0.9, color=color, alpha=0.55, zorder=2)
    for _, r in b.iterrows():
        if r["n"]:
            ax2.text(r["lo"] + w / 2, r["n"], f"{int(r['n'])}", ha="center", va="bottom", fontsize=FONT["tiny"], color=INK)
    ax2.set_ylabel("answers", color=MUTED, fontsize=FONT["label"])
    ax2.set_ylim(0, max(1, b["n"].max()) * 1.3)
    ax2.set_xlabel("final confidence reported by the system", color=MUTED, fontsize=FONT["label"])
    ax2.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    return _save(fig, out), ece


# ----------------------------------------------------------------- 4. ablation
def ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, high-risk accuracy, cost and latency for full NeuroRoute and each ablation present."""
    rows = []
    for name, label in ABLATION_ORDER:
        g = df[df["system"] == name]
        if g.empty:
            continue
        hr = g[g["tier"] == "high_risk"]
        rows.append({"system": name, "label": label, "accuracy": g["correct"].mean(),
                     "acc_high_risk": hr["correct"].mean() if len(hr) else np.nan,
                     "cost_1k": g["cost_usd"].mean() * 1000, "latency_s": g["latency_ms"].mean() / 1000})
    return pd.DataFrame(rows)


def plot_ablation(df: pd.DataFrame, out: Union[str, Path]) -> Optional[Path]:
    """Three small multiples (one measure each, never a shared second axis): accuracy, high-risk accuracy,
    cost per 1k queries. Full NeuroRoute in its colour, variants muted; always-large as a reference line."""
    t = ablation_table(df)
    if len(t) < 2:
        return None
    large = df[df["system"] == "always_large"]
    refs = {"accuracy": large["correct"].mean() if len(large) else None,
            "acc_high_risk": large.loc[large["tier"] == "high_risk", "correct"].mean() if len(large) else None,
            "cost_1k": large["cost_usd"].mean() * 1000 if len(large) else None}
    panels = [("accuracy", "Accuracy (all queries)", lambda v: f"{v:.1%}"),
              ("acc_high_risk", "Accuracy (high-risk queries)", lambda v: f"{v:.1%}"),
              ("cost_1k", "Cost per 1,000 queries", _usd)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
    fig.patch.set_facecolor(BG)
    ys = np.arange(len(t))[::-1]
    colors = [SYSTEM_STYLE["neuroroute"]["color"] if s == "neuroroute" else RECESSIVE for s in t["system"]]
    for ax, (col, title, fmt) in zip(axes, panels):
        _style(ax, grid_axis="x")
        vals = t[col].fillna(0).to_numpy()
        ref = refs[col]
        span = max([*vals, ref or 0]) or 1
        ax.barh(ys, vals, height=0.62, color=colors, zorder=2)
        full = t.loc[t["system"] == "neuroroute", col]
        for y, v, s in zip(ys, vals, t["system"]):
            drop = ""
            if col != "cost_1k" and s != "neuroroute" and len(full):
                drop = f"  {(v - full.iloc[0]) * 100:+.1f} pts".replace("-", "\u2212")
            ax.text(v + span * 0.02, y, fmt(v) + drop, va="center", fontsize=FONT["annotation"], color=INK,
                    fontweight="bold" if s == "neuroroute" else "normal")
        if ref is not None and not np.isnan(ref):
            ax.axvline(ref, color=SYSTEM_STYLE["always_large"]["color"], linewidth=1.3, linestyle=(0, (3, 2)), zorder=3)
            ax.text(ref, len(t) - 0.45, f"always-large\n{fmt(ref)}", ha="center", va="bottom", fontsize=FONT["tiny"],
                    color=MUTED, linespacing=1.15)
        ax.set_xlim(0, span * (1.32 if col == "cost_1k" else 1.6))
        ax.set_title(title, loc="left", fontsize=FONT["panel"], color=INK, fontweight="bold", pad=SPACE["title_pad"])
        ax.tick_params(axis="x", labelsize=FONT["note"])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if col == "cost_1k":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _usd(v) if v else "$0"))
        else:
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])           # accuracy tops out at 100%: no 120% tick
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(ys, t["label"], fontsize=FONT["label"], color=INK)
    fig.tight_layout()
    headline = "Ablation: what each NeuroRoute stage contributes"
    if "neuroroute" in set(t["system"]) and len(t) > 1:
        base = t.loc[t["system"] == "neuroroute", "accuracy"].iloc[0]
        worst = t[t["system"] != "neuroroute"].assign(drop=lambda x: base - x["accuracy"]).sort_values("drop").iloc[-1]
        headline = (f"Ablation: removing {worst['label'][3:].strip().lower()} costs the most accuracy "
                    f"(\u2212{worst['drop'] * 100:.1f} pts)")
    fig.text(0.01, 1.10, headline, ha="left", fontsize=FONT["headline"], color=INK, fontweight="bold")
    fig.text(0.01, 1.04, f"each variant switches one stage off (config.AblationConfig) · "
             f"{int(df[df['system'] == 'neuroroute'].shape[0])} queries each · dashed line = always-large",
             fontsize=FONT["annotation"], color=MUTED, ha="left")
    return _save(fig, out)


# ----------------------------------------------------------------- 5. thresholds over time
def _history(src: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src
    with open(src, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def plot_thresholds(history: Union[str, Path, pd.DataFrame], out_path: Union[str, Path],
                    title: str = "Acceptance thresholds learned from labelled queries") -> Path:
    """Top: threshold per risk tier after each optimizer update (solid; update 0 = starting value) and the
    loss-minimising target it moves toward (dashed). Bottom: the evidence behind it, i.e. unnecessary escalations
    and confident-wrong answers at the thresholds in force, summed over tiers."""
    df = _history(history).sort_values(["update_id", "tier"])
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.8, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    fig.patch.set_facecolor(BG)
    _style(ax)
    _style(ax2)
    last_x = int(df["update_id"].max())
    for tier, color in TIER_COLORS.items():
        d = df[df.tier == tier]
        if d.empty:
            continue
        xs = [0] + list(d["update_id"])
        ys = [float(d.iloc[0]["before"])] + list(d["after"])
        ax.plot(xs, ys, color=color, linewidth=2, marker=icon_path(TIER_ICON[tier]), markersize=8,
                markeredgecolor=BG, markeredgewidth=0.6)
        t = d.dropna(subset=["target"])
        if not t.empty:
            ax.plot(t["update_id"], t["target"], color=color, linewidth=1.1, linestyle=(0, (3, 3)), alpha=0.75)
        label = f"{tier} risk  {ys[0]:.2f} → {ys[-1]:.2f}" + ("" if not t.empty else "  (too few samples)")
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=FONT["label"], color=INK, fontweight="bold")
    ax.set_ylabel("confidence threshold to accept", color=MUTED, fontsize=FONT["label"])
    _titles(fig, ax, title, "solid = threshold in force · dashed = loss-minimising target it moves toward")
    ax.set_xlim(-0.3, last_x + 3.2)
    agg = df.groupby("update_id")[["unnecessary_escalations", "confident_wrong"]].sum()
    ax2.plot(agg.index, agg["unnecessary_escalations"], color=MUTED, linewidth=1.8)
    ax2.plot(agg.index, agg["confident_wrong"], color=INK, linewidth=1.8, linestyle=(0, (5, 2)))
    u_end, w_end = agg["unnecessary_escalations"].iloc[-1], agg["confident_wrong"].iloc[-1]
    gap = (agg.values.max() or 1) * 0.12
    dy_u, dy_w = (6, -6) if abs(u_end - w_end) < gap and u_end >= w_end else ((-6, 6) if abs(u_end - w_end) < gap else (0, 0))
    for col, txt, c, dy in (("unnecessary_escalations", "unnecessary escalations", MUTED, dy_u),
                            ("confident_wrong", "confident-wrong answers", INK, dy_w)):
        ax2.annotate(txt, (agg.index[-1], agg[col].iloc[-1]), xytext=(6, dy), textcoords="offset points",
                     va="center", fontsize=FONT["note"], color=c)
    ax2.set_ylabel("count in window", color=MUTED, fontsize=FONT["note"])
    ax2.set_xlabel("optimizer update (every N labelled queries)", color=MUTED, fontsize=FONT["label"])
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    return _save(fig, out_path)


# ----------------------------------------------------------------- all of them
def make_plots(per_query: Union[pd.DataFrame, str, Path], out_dir: Union[str, Path], cfg: Optional[Config] = None,
               history: Union[str, Path, pd.DataFrame, None] = None, simulated: Optional[bool] = None) -> list[Path]:
    """Draw every chart the data allows; charts whose data is missing are skipped with a note on stdout.
    ``simulated`` (default: the per-query "simulated" column, else the summary.md beside the CSV) adds a
    SIMULATED watermark to every chart."""
    global _SIMULATED
    df = per_query if isinstance(per_query, pd.DataFrame) else pd.read_csv(per_query)
    if simulated is None:
        if "simulated" in df:
            simulated = bool(df["simulated"].astype(str).str.lower().isin(("true", "1")).any())
        elif not isinstance(per_query, pd.DataFrame):
            md = Path(per_query).with_name("summary.md")
            simulated = md.exists() and "(mock mode" in md.read_text(encoding="utf-8")[:300]
    _SIMULATED = bool(simulated)
    df["correct"] = df["correct"].astype(bool)
    out_dir = Path(out_dir)
    curve_csv = Path(__file__).resolve().parent.parent / "results" / "learned_router_curve.csv"
    curve = pd.read_csv(curve_csv) if curve_csv.exists() else None
    made = [plot_pareto(df, out_dir / "pareto.png", curve), plot_latency_by_tier(df, out_dir / "latency_tier.png")]
    if "confidence" in df and df.loc[df["system"] == "neuroroute", "confidence"].notna().any():
        p, ece = plot_calibration(df, out_dir / "calibration.png")
        (out_dir / "calibration.json").write_text(json.dumps({"system": "neuroroute", "ece": ece}), encoding="utf-8")
        made.append(p)
    else:
        print("  skip calibration: no NeuroRoute confidences in the results (re-run run_benchmark.py)")
    p = plot_ablation(df, out_dir / "ablation.png")
    if p:
        made.append(p)
    else:
        print("  skip ablation: run `python eval/run_benchmark.py --ablations` first")
    if history is None and cfg is not None:
        history = cfg.optimizer.history_file
    if isinstance(history, pd.DataFrame) or (history is not None and Path(history).exists()
                                             and Path(history).stat().st_size):
        made.append(plot_thresholds(history, out_dir / "thresholds.png"))
    else:
        print(f"  skip thresholds: no optimizer history at {history} (run scripts/optimize_thresholds.py)")
    return made


def main() -> None:
    """Command line: draw every chart from a benchmark folder."""
    from config import ROOT, load_config

    ap = argparse.ArgumentParser(description="Draw the benchmark charts")
    ap.add_argument("--run", default=str(ROOT / "results" / "benchmark" / "latest"),
                    help="benchmark folder holding per_query.csv")
    ap.add_argument("--history", default=None, help="optimizer history JSONL (default: config)")
    ap.add_argument("--out", default=None, help="output folder (default: <run>/plots)")
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "plots"
    for p in make_plots(run / "per_query.csv", out, cfg=load_config(), history=a.history):
        print("saved", p)


if __name__ == "__main__":
    main()
