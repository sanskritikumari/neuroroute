"""Input validation shared by the dashboard (app.py) and the API (api.py).

    text, problem = validate_query(raw, max_chars=2000)
    if problem: show(problem)          # a plain-English sentence; ``text`` is the cleaned question otherwise

A question is refused when it is
  * not text at all (None, bytes, a number)          "That isn't text: …"
  * empty after trimming                             "Type a question first."
  * longer than ``max_chars``                        "The question is 2,431 characters; the limit is 2,000. …"
  * binary data (control characters or U+FFFD)       "That looks like binary data, not text. …"
  * no letters or digits (only symbols / emoji)      "That doesn't look like a question. …"
Cleaning: Unicode NFC, control characters other than newline / tab removed, outer whitespace trimmed.
``validate_image`` checks an uploaded image file opens as an image and is not too large.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Optional, Union

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WORDISH = re.compile(r"[^\W_]", re.UNICODE)          # any letter or digit, in any script


def validate_query(raw: Any, max_chars: int = 2000) -> tuple[str, Optional[str]]:
    """(cleaned question, None) or ("", why it was refused, in one plain sentence)."""
    if isinstance(raw, (bytes, bytearray)):
        return "", "That isn't text: paste or type the question as plain text."
    if not isinstance(raw, str):
        return "", "That isn't text: type the question as plain text."
    if raw and (len(_CONTROL.findall(raw)) + raw.count("�")) / len(raw) > 0.05:
        return "", "That looks like binary data, not text. Paste or type the question as plain text."
    text = _CONTROL.sub("", unicodedata.normalize("NFC", raw)).strip()
    if not text:
        return "", "Type a question first."
    if len(text) > max_chars:
        return "", (f"The question is {len(text):,} characters; the limit is {max_chars:,}. Shorten it, or ask "
                    "about one part at a time.")
    if not _WORDISH.search(text):
        return "", "That doesn't look like a question: it has no letters or numbers. Type it in words."
    return text, None


def validate_image(path: Union[str, Path], max_bytes: int = 10_000_000) -> Optional[str]:
    """None when ``path`` is a readable image within ``max_bytes``, else why not (one plain sentence)."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError:
        return "The image could not be read. Try uploading it again."
    if size > max_bytes:
        return f"The image is {size / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."
    try:
        from PIL import Image

        with Image.open(p) as im:
            im.verify()
    except Exception:  # noqa: BLE001 - any decoder error means "not an image we can read"
        return "That file isn't an image we can read. Upload a PNG, JPEG, WEBP, BMP or TIFF."
    return None
