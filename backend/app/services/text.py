"""Text normalisation shared by OCR and extraction."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"[ \t\u00a0]+")


def normalize_text(text: str) -> str:
    """Return a stable, searchable form of OCR text.

    Unicode is NFKC-normalised, horizontal whitespace is collapsed, and
    trailing spaces are removed per line. Line breaks are preserved so that
    layout information is not silently destroyed.
    """

    if not text:
        return ""

    normalised = unicodedata.normalize("NFKC", text).replace("\r\n", "\n")
    lines = [_WHITESPACE.sub(" ", line).strip() for line in normalised.split("\n")]
    return "\n".join(line for line in lines if line)
