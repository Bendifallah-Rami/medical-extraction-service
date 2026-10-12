"""
OCR output quality scoring — app/ocr/quality.py

Printed-text OCR engines (Tesseract / EasyOCR) do not fail loudly on
handwriting: they return plausible-looking *confidence* values together with
garbage text (stray symbols, 1-2 letter fragments, Latin/Arabic confetti).

This module scores how much a list of extracted blocks looks like real
language, so the orchestrator can decide to re-run the document through the
handwriting engine (TrOCR) and keep whichever result is better.

Only text statistics are used — no medical content is ever logged.
"""

from __future__ import annotations

import re
from typing import Iterable

from app.models.schemas import ContentItem

# Printed OCR whose mean confidence is at/above this AND whose text looks like
# real words is trusted as-is (no handwriting attempt, no extra latency).
AUTO_HTR_CONF_TRIGGER: float = 0.85

# Text plausibility below this is treated as garbage regardless of confidence.
AUTO_HTR_PLAUSIBILITY_TRIGGER: float = 0.55

# Number of letters/digits after which a result is considered "complete enough".
_VOLUME_SATURATION_CHARS: int = 120

_PUNCT_STRIP = " \t\r\n.,;:!?()[]{}\"'«»<>|\\/=~_*#@&%$+-–—…`^"


def _is_arabic(ch: str) -> bool:
    return "\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f"


def _token_weight(token: str) -> float:
    """Return 1.0 for a word-like token, 0.0 for junk, fractions in between."""
    core = token.strip(_PUNCT_STRIP)
    if not core:
        return 0.0  # pure symbols: "|", "~~", "\\", "=="

    letters = [c for c in core if c.isalpha()]
    digits = [c for c in core if c.isdigit()]

    if not letters:
        # numbers: a lone digit is usually noise, longer numbers are real (dates, doses)
        return 1.0 if len(digits) >= 2 else 0.0

    # Mixed Latin + Arabic letters inside ONE token is a classic OCR-garbage signature.
    arabic_n = sum(1 for c in letters if _is_arabic(c))
    if 0 < arabic_n < len(letters):
        return 0.0

    ratio_letters = len(letters) / len(core)
    if ratio_letters < 0.6:
        return 0.2

    if len(letters) >= 3:
        return 1.0
    if len(letters) == 2:
        return 0.5  # "de", "le", "mg", "1g" are legitimate but also frequent noise
    return 0.15  # single letter


def text_plausibility(text: str) -> float:
    """Fraction (0..1) of tokens in ``text`` that look like real words/numbers."""
    tokens = text.split()
    if not tokens:
        return 0.0
    return sum(_token_weight(t) for t in tokens) / len(tokens)


def _alnum_count(items: Iterable[ContentItem]) -> int:
    return sum(1 for it in items for c in it.text if c.isalnum())


def items_plausibility(items: list[ContentItem]) -> float:
    """Plausibility over the concatenated text of all blocks."""
    if not items:
        return 0.0
    return text_plausibility(" ".join(it.text for it in items))


def mean_confidence(items: list[ContentItem]) -> float:
    if not items:
        return 0.0
    return sum(it.confidence for it in items) / len(items)


def quality_score(items: list[ContentItem]) -> float:
    """
    Composite quality in 0..1: confidence x plausibility x volume.

    Volume rewards engines that recovered most of the page instead of one
    lucky fragment.
    """
    if not items:
        return 0.0
    volume = 0.5 + 0.5 * min(1.0, _alnum_count(items) / _VOLUME_SATURATION_CHARS)
    return mean_confidence(items) * items_plausibility(items) * volume


def needs_handwriting_pass(items: list[ContentItem]) -> bool:
    """True when printed-OCR output is suspicious enough to try the HTR engine."""
    if not items:
        return True
    if mean_confidence(items) < AUTO_HTR_CONF_TRIGGER:
        return True
    return items_plausibility(items) < AUTO_HTR_PLAUSIBILITY_TRIGGER


_ARABIC_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d3]")
_LATIN_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")


def detect_script_language(items: Iterable[ContentItem], hint: str = "auto") -> str:
    """
    Pick the MS2 ``source_language`` ("ar" or "fr") from the extracted text.

    An explicit hint ("ar" / "fr" / "en") wins. Otherwise Arabic is chosen only
    when Arabic letters are the *majority* of all letters — a few stray Arabic
    glyphs produced by OCR noise on a French page must not flip the language.
    """
    h = (hint or "auto").strip().lower()
    if h in ("ar", "ara", "arabic"):
        return "ar"
    if h in ("fr", "fra", "french", "en", "eng", "english"):
        return "fr"  # MS2 contract only distinguishes Arabic from Latin-script sources

    text = " ".join(it.text for it in items)
    arabic_n = len(_ARABIC_RE.findall(text))
    latin_n = len(_LATIN_RE.findall(text))
    total = arabic_n + latin_n
    if total == 0:
        return "fr"
    return "ar" if arabic_n / total > 0.5 else "fr"
