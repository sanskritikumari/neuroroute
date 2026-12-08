"""The NeuroRoute mark, drawn from the palette (ui/theme.py): a four-point anzac star on a blackcurrant tile, reached
by a short routing path of two nodes, the cheap path climbing to a confident answer.

    logo_svg()              # the full mark (tile, star, routing path), any size: scalable SVG
    logo_svg(tile=False)    # the mark on a transparent background (the app header, on the dark page)
    favicon_svg()           # the star alone on the tile: legible at 16-32 px

scripts/brand/make_assets.py renders these to docs/assets/ (SVG, PNG, ICO).
"""
from __future__ import annotations

from ui.theme import P, mix

ANZAC, TILE, CREAM = P["anzac"], P["blackcurrant"], P["almond_cream"]
PATH = mix(P["anzac"], P["blackcurrant"], 0.35)          # the routing path: anzac, quieter than the star


def star_path(cx: float, cy: float, r: float, pinch: float = 0.16) -> str:
    """A four-point star (the ✦ sparkle) as an SVG path: points at r, sides curving in to ``pinch`` x r."""
    k = r * pinch
    return (f"M{cx:.2f},{cy - r:.2f} Q{cx + k:.2f},{cy - k:.2f} {cx + r:.2f},{cy:.2f} "
            f"Q{cx + k:.2f},{cy + k:.2f} {cx:.2f},{cy + r:.2f} Q{cx - k:.2f},{cy + k:.2f} {cx - r:.2f},{cy:.2f} "
            f"Q{cx - k:.2f},{cy - k:.2f} {cx:.2f},{cy - r:.2f} Z")


def logo_svg(size: int = 512, tile: bool = True, title: str = "NeuroRoute") -> str:
    """The NeuroRoute mark as an SVG document on a 100 x 100 grid, rendered at ``size`` px."""
    bg = f'<rect width="100" height="100" rx="22" fill="{TILE}"/>' if tile else ""
    route = (f'<path d="M22,80 L40,62 L57,50" fill="none" stroke="{PATH}" stroke-width="4.5" stroke-linecap="round" '
             f'stroke-linejoin="round"/>'
             f'<circle cx="22" cy="80" r="6" fill="{TILE if tile else P["near_black"]}" stroke="{PATH}" stroke-width="4"/>'
             f'<circle cx="40" cy="62" r="4.5" fill="{PATH}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="{size}" height="{size}" '
            f'role="img" aria-label="{title}"><title>{title}</title>{bg}{route}'
            f'<path d="{star_path(62, 40, 28)}" fill="{ANZAC}"/>'
            f'<circle cx="62" cy="40" r="3.2" fill="{TILE if tile else P["near_black"]}"/></svg>')


def favicon_svg(size: int = 64) -> str:
    """The favicon: the star alone, large, on the tile (the routing path is too fine at 16-32 px)."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="{size}" height="{size}">'
            f'<rect width="100" height="100" rx="22" fill="{TILE}"/>'
            f'<path d="{star_path(50, 50, 38, 0.17)}" fill="{ANZAC}"/></svg>')


def header_mark(px: int = 44) -> str:
    """The mark for the app header, inline (decorative: the header's text says "NeuroRoute")."""
    return logo_svg(px, tile=True).replace('role="img" aria-label="NeuroRoute"', 'aria-hidden="true" class="nr-logo"') \
        .replace("<title>NeuroRoute</title>", "")
