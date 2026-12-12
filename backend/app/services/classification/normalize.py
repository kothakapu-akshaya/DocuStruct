"""Deterministic text normalisation for document classification.

The classifier works on OCR output, so normalisation must be conservative:
it should remove presentation noise without erasing the words, identifiers
and amounts that distinguish document types. Case is folded because OCR
frequently changes case; line structure is collapsed because TF-IDF word and
character n-grams do not use layout.
"""

from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f]+")
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_QUOTES = re.compile(r"[\u2018\u2019\u201a\u201b\u2032]|[\u201c\u201d\u201e\u2033]")
_MULTI_LINE = re.compile(r"\n+")


def normalize_for_classification(text: str) -> str:
    """Return lower-cased, whitespace-collapsed text for feature extraction.

    Steps (all deterministic):

    1. Unicode NFKC normalisation and control-character removal.
    2. Curly quotes and typographic dashes normalised to ASCII.
    3. Lower-casing.
    4. Horizontal whitespace collapsed and line breaks collapsed to spaces.

    Digits, currency symbols, punctuation and identifiers are preserved:
    they carry document-type signal (e.g. ``amount due`` versus ``change``).
    """

    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if not text:
        return ""

    normalised = unicodedata.normalize("NFKC", text)
    normalised = _CONTROL.sub(" ", normalised)
    normalised = _DASHES.sub("-", normalised)
    normalised = _QUOTES.sub('"', normalised)
    normalised = normalised.replace("\r\n", "\n").replace("\r", "\n")
    normalised = normalised.lower()
    normalised = _HORIZONTAL.sub(" ", normalised)
    normalised = _MULTI_LINE.sub(" ", normalised)
    return _HORIZONTAL.sub(" ", normalised).strip()


def is_meaningful_text(text: str, *, min_alnum: int = 12) -> bool:
    """Return True when ``text`` contains enough alphanumeric content.

    OCR failures often return punctuation-only or nearly empty pages. Such
    pages must never be classified confidently.
    """

    if not isinstance(text, str):
        return False
    normalised = normalize_for_classification(text)
    return sum(character.isalnum() for character in normalised) >= min_alnum
