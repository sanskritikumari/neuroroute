"""Keyboard focus check: tab through the dashboard and report every focused element without a visible indicator
(an outline at least 2px wide, or a box-shadow ring), and what each focused control is called.

    python scripts/a11y/focus_check.py --url http://localhost:8501
"""
from __future__ import annotations

import argparse
import json
import time

FOCUS_JS = r"""
() => {
  const e = document.activeElement; if (!e || e === document.body) return null;
  const cs = getComputedStyle(e);
  // the ring may be drawn on the element or on a wrapper (checkboxes, select boxes, the uploader)
  let ring = null;
  for (let x = e, i = 0; x && i < 4; x = x.parentElement, i++) {
    const s = getComputedStyle(x);
    const w = parseFloat(s.outlineWidth) || 0;
    if ((s.outlineStyle !== 'none' && w >= 2) || (s.boxShadow && s.boxShadow !== 'none')) {
      ring = {on: x === e ? 'self' : 'wrapper ' + i, outline: s.outlineStyle + ' ' + s.outlineWidth + ' ' + s.outlineColor,
              shadow: s.boxShadow.slice(0, 60)}; break; }
  }
  const name = (e.getAttribute('aria-label') || e.innerText || e.getAttribute('title') || e.value || '').trim().slice(0, 50);
  const r = e.getBoundingClientRect();
  return {tag: e.tagName.toLowerCase(), role: e.getAttribute('role'), name, ring, visible: r.width > 0 && r.height > 0,
          testid: e.closest('[data-testid]')?.getAttribute('data-testid')};
}
"""


def main(argv: "list | None" = None) -> int:
    """Tab through the landing page and a result page."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--tabs", type=int, default=70)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    seen, report = set(), []
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1600, "height": 1000})
        pg.goto(a.url)
        pg.wait_for_selector("text=cheapest path that is still confident", timeout=90000)
        time.sleep(2.5)
        for phase in ("landing", "result"):
            if phase == "result":
                pg.get_by_role("button", name="🪜 Forced escalation").first.click()
                time.sleep(1)
                pg.wait_for_function("document.querySelector('.stApp').getAttribute('data-test-script-state')!=='running'",
                                     timeout=90000)
                time.sleep(2)
                pg.mouse.click(5, 5)
            for _ in range(a.tabs):
                pg.keyboard.press("Tab")
                time.sleep(0.08)
                f = pg.evaluate(FOCUS_JS)
                if not f:
                    continue
                key = (phase, f["tag"], f["name"], f["testid"])
                if key in seen:
                    continue
                seen.add(key)
                report.append({**f, "phase": phase})
        b.close()
    bad = [r for r in report if r["visible"] and not r["ring"]]
    unnamed = [r for r in report if r["visible"] and not r["name"]]
    print(f"{len(report)} focus stops · {len(bad)} without a visible indicator · {len(unnamed)} without a name")
    for r in bad + unnamed:
        print("  ", r)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"stops": report, "no_ring": bad, "unnamed": unnamed}, fh, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
