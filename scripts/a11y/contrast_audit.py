"""Browser contrast audit of the running dashboard (WCAG 2.x).

    python scripts/a11y/contrast_audit.py --url http://localhost:8501 --out results/a11y_contrast.json

Drives the app through every page state (landing, each example card, the receipt photo, a budget cap, an outage,
the Benchmark and Logs tabs, the sidebar, open expanders) plus a gallery of every banner and badge state, and for
each visible text node takes its computed colour and the colour actually behind it (ancestor backgrounds composited,
alpha included). Text is "large" at >= 24 px, or >= 18.66 px and bold (WCAG); large text needs 3:1, other text 4.5:1.
Disabled controls are reported apart: WCAG exempts inactive components. Also reports buttons without an accessible
name and images without a text alternative.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WALK_JS = r"""
() => {
  const parse = s => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const p = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; };
  const over = (top, bot) => { const a = top[3] + bot[3] * (1 - top[3]); if (!a) return [0,0,0,0];
    return [0,1,2].map(i => (top[i]*top[3] + bot[i]*bot[3]*(1-top[3])) / a).concat([a]); };
  function bgOf(el) {
    const stack = []; let gradient = false;
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.backgroundImage && cs.backgroundImage !== 'none' && !cs.backgroundImage.startsWith('url')) gradient = true;
      const c = parse(cs.backgroundColor); if (c && c[3] > 0) stack.push(c);
      if (c && c[3] >= 1) break;
    }
    let bg = [255,255,255,1];
    for (let i = stack.length - 1; i >= 0; i--) bg = over(stack[i], bg);
    return {bg, gradient};
  }
  function opacityOf(el) { let o = 1; for (let e = el; e && e.nodeType === 1; e = e.parentElement) o *= +getComputedStyle(e).opacity; return o; }
  const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = walker.nextNode())) {
    const text = n.textContent.trim(); if (!text) continue;
    const el = n.parentElement; if (!el || el.closest('svg') || el.closest('script,style,noscript')) continue;
    const r = el.getBoundingClientRect(); if (r.width < 1 || r.height < 1) continue;
    const cs = getComputedStyle(el); if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    const op = opacityOf(el); if (op < 0.05) continue;
    const fg = parse(cs.color); const {bg, gradient} = bgOf(el);
    const disabled = !!el.closest('[disabled],[aria-disabled="true"],[data-disabled="true"]') ||
                     !!(el.closest('label') && el.closest('[data-testid="stSlider"],[data-testid="stSelectSlider"]')?.querySelector('[aria-disabled="true"],[disabled]'));
    const tid = el.closest('[data-testid]')?.getAttribute('data-testid') || '';
    const cls = (el.closest('[class*="nr-"]')?.className || '').toString().split(' ').filter(c => c.startsWith('nr-')).slice(0,3).join('.');
    out.push({text: text.slice(0, 60), fg, bg, gradient, opacity: op, size: parseFloat(cs.fontSize),
              weight: parseInt(cs.fontWeight) || 400, disabled, where: cls || tid || el.tagName.toLowerCase()});
  }
  return out;
}
"""

NAMES_JS = r"""
() => {
  const bad = [];
  document.querySelectorAll('button, [role="button"], a[href], input, textarea, select, [role="tab"], [role="slider"], [role="switch"], [role="checkbox"], [role="radio"]').forEach(e => {
    const r = e.getBoundingClientRect(); if (r.width < 1 || r.height < 1) return;
    const name = (e.getAttribute('aria-label') || e.getAttribute('aria-labelledby') && document.getElementById(e.getAttribute('aria-labelledby'))?.textContent ||
                  e.textContent || e.getAttribute('title') || (e.labels && e.labels[0] && e.labels[0].textContent) || e.getAttribute('placeholder') || '').trim();
    if (!name) bad.push({tag: e.tagName.toLowerCase(), role: e.getAttribute('role'), testid: e.closest('[data-testid]')?.getAttribute('data-testid'),
                         html: e.outerHTML.slice(0, 160)});
  });
  const imgs = [];
  document.querySelectorAll('img').forEach(i => { const r = i.getBoundingClientRect(); if (r.width < 2) return;
    const alt = i.getAttribute('alt'); if (alt === null || !alt.trim() || alt === '0') imgs.push({src: (i.src || '').slice(0, 80), alt}); });
  const svgs = [];
  document.querySelectorAll('svg').forEach(s => { const r = s.getBoundingClientRect(); if (r.width < 2) return;
    const hidden = s.getAttribute('aria-hidden') === 'true' || s.closest('[aria-hidden="true"]');
    const named = s.getAttribute('aria-label') || s.querySelector('title') || s.getAttribute('role') === 'img' && s.getAttribute('aria-label');
    if (!hidden && !named) svgs.push({testid: s.closest('[data-testid]')?.getAttribute('data-testid'), cls: s.getAttribute('class'), html: s.outerHTML.slice(0, 120)});
  });
  return {unnamed: bad, images: imgs, svgs};
}
"""


def lum(c: list) -> float:
    """WCAG relative luminance of an [r, g, b, ...] colour (0-255)."""
    def ch(v: float) -> float:
        v /= 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(c[0]) + 0.7152 * ch(c[1]) + 0.0722 * ch(c[2])


def ratio(fg: list, bg: list, opacity: float = 1.0) -> float:
    """WCAG contrast of ``fg`` (with its alpha times ``opacity``) composited over ``bg``."""
    a = fg[3] * opacity
    f = [fg[i] * a + bg[i] * (1 - a) for i in range(3)]
    l1, l2 = sorted((lum(f), lum(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def hexof(c: list) -> str:
    """#RRGGBB of an [r, g, b, ...] colour."""
    return "#%02X%02X%02X" % tuple(round(v) for v in c[:3])


def main(argv: "list | None" = None) -> int:
    """Run the audit and write the JSON report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--gallery", default=None, help="a static HTML gallery of banner / badge states to audit too")
    ap.add_argument("--out", default=str(ROOT / "results" / "a11y_contrast.json"))
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    rows, names = [], {"unnamed": [], "images": [], "svgs": []}

    def grab(pg: "object", state: str) -> None:
        print(f"  audit: {state}", flush=True)
        for r in pg.evaluate(WALK_JS):
            r["state"] = state
            rows.append(r)
        nm = pg.evaluate(NAMES_JS)
        for k in names:
            names[k] += [{**x, "state": state} for x in nm[k]]

    def idle(pg: "object") -> None:
        time.sleep(0.8)
        pg.wait_for_function("document.querySelector('.stApp')?.getAttribute('data-test-script-state')!=='running'",
                             timeout=90000)
        time.sleep(1.5)

    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1600, "height": 1000})
        pg.goto(a.url)
        pg.wait_for_selector("text=cheapest path that is still confident", timeout=90000)
        time.sleep(2.5)
        grab(pg, "landing")
        try:
            pg.locator('[data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"]').first.click(
                timeout=5000)
            time.sleep(1.2)
            grab(pg, "sidebar")
        except Exception as e:  # noqa: BLE001
            print("  (sidebar control not found:", str(e)[:80], ")")
        for label in ["⚡ Easy fact", "📄 Company docs", "🧮 Math", "💊 Risky medical", "🪜 Forced escalation",
                      "💰 Budget-limited", "🧾 Receipt photo"]:
            pg.get_by_role("button", name=label).first.click()
            idle(pg)
            for ex in pg.locator('[data-testid="stExpander"] details:not([open]) summary').all():
                try:
                    ex.click(timeout=3000)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.8)
            grab(pg, label)
        pg.get_by_role("tab", name="📊 Benchmark").click()
        idle(pg)
        grab(pg, "benchmark")
        pg.get_by_role("tab", name="🧾 Logs").click()
        idle(pg)
        grab(pg, "logs")
        if a.gallery:
            pg.goto(Path(a.gallery).resolve().as_uri())
            time.sleep(1.5)
            grab(pg, "gallery")
        b.close()

    seen = {}
    for r in rows:
        large = r["size"] >= 24 or (r["size"] >= 18.66 and r["weight"] >= 700)
        need = 3.0 if large else 4.5
        cr = ratio(r["fg"], r["bg"], r["opacity"])
        key = (hexof(r["fg"]) + ("" if r["fg"][3] >= 0.999 and r["opacity"] >= 0.999 else f"@{r['fg'][3] * r['opacity']:.2f}"),
               hexof(r["bg"]), "large" if large else "normal", r["disabled"])
        e = seen.setdefault(key, {"fg": key[0], "bg": key[1], "size": key[2], "disabled": r["disabled"],
                                  "ratio": round(cr, 2), "need": need, "count": 0, "examples": [], "where": set(),
                                  "states": set(), "gradient": False})
        e["count"] += 1
        e["ratio"] = min(e["ratio"], round(cr, 2))
        e["gradient"] |= r["gradient"]
        e["where"].add(r["where"])
        e["states"].add(r["state"])
        if len(e["examples"]) < 3 and r["text"] not in e["examples"]:
            e["examples"].append(r["text"])
    table = sorted(({**v, "where": sorted(v["where"])[:4], "states": sorted(v["states"]),
                     "pass": v["ratio"] >= v["need"]} for v in seen.values()), key=lambda v: v["ratio"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"pairs": table, **names}, indent=1, ensure_ascii=False), encoding="utf-8")
    fails = [t for t in table if not t["pass"] and not t["disabled"]]
    print(f"{len(table)} text/background pairs · {len(fails)} below the WCAG minimum (enabled text) · "
          f"{len(names['unnamed'])} unnamed controls · {len(names['images'])} images without alt · "
          f"{len(names['svgs'])} unlabelled svgs")
    for t in fails:
        print(f"  FAIL {t['ratio']:>5}:1 < {t['need']} {t['fg']} on {t['bg']} ({t['size']}) ×{t['count']} "
              f"{t['where']} e.g. {t['examples'][:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
