// Accessible names for Streamlit's own controls, which the app cannot set from Python (docs/accessibility.md).
// Injected once through a zero-height component; re-applied whenever Streamlit redraws.
(function () {
  const doc = window.parent.document;
  const name = (el, label) => { if (el && !(el.getAttribute('aria-label') || '').trim()) el.setAttribute('aria-label', label); };
  function fix() {
    // the sidebar's open / close arrow (an icon-only button)
    doc.querySelectorAll('[data-testid="stBaseButton-headerNoPadding"], [data-testid="stSidebarCollapseButton"] button')
      .forEach(b => name(b, b.closest('[data-testid="stSidebar"]') ? 'Close the settings sidebar' : 'Open the settings sidebar'));
    doc.querySelectorAll('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button')
      .forEach(b => name(b, 'Open the settings sidebar'));
    // the image uploader's file input
    doc.querySelectorAll('input[type="file"]').forEach(i => name(i, 'Upload an image (optional)'));
    // help ("?") icons: a named image; the help text itself is the tooltip
    doc.querySelectorAll('[data-testid="stTooltipHoverTarget"] svg, [data-testid="stTooltipIcon"] svg').forEach(s => {
      s.setAttribute('role', 'img'); name(s, 'More information');
    });
    // decorative icons in the JSON viewer
    doc.querySelectorAll('[data-testid="stJson"] svg').forEach(s => s.setAttribute('aria-hidden', 'true'));
    // st.image sets alt="0": use the image's caption (the charts' captions describe them)
    doc.querySelectorAll('img').forEach(img => {
      const alt = img.getAttribute('alt');
      if (alt && alt !== '0') return;
      let cap = null;
      for (let e = img.parentElement, i = 0; e && i < 5 && !cap; e = e.parentElement, i++)
        cap = e.querySelector('[data-testid="stImageCaption"], [data-testid="caption"], figcaption');
      img.setAttribute('alt', cap ? cap.textContent.trim() : 'image');
    });
  }
  fix();
  new MutationObserver(() => { clearTimeout(window.__nrA11y); window.__nrA11y = setTimeout(fix, 50); })
    .observe(doc.body, {subtree: true, childList: true});
})();
