"""Conservative Arabic logical-order reconstruction for native PDF text.

Two layers of RTL fix-up are provided:

1. **Character-level** (original) — ``reconstruct_line_text()``:
   Detects when Arabic characters within a word are stored in reversed
   (visual) order and reverses each RTL character run individually.
   Triggered by Presentation Form glyphs or the definite-article heuristic.

2. **Word-level** (new) — ``fix_arabic_word_order()``:
   Detects when whole Arabic words across a line are stored in visual
   left-to-right order (typical of Chrome/Skia PDFs).  Uses the monotonic
   increase of span ``origin_x`` values as the signal: if the glyphs were
   laid out left-to-right their x-origins increase, meaning the rightmost
   Arabic word (read first) was stored last — reversing the token list
   restores logical reading order.
"""

from __future__ import annotations

import unicodedata


_RTL_CLASSES = {"AL", "AN", "R"}
_PRESENTATION_FORM_START = 0xFE70
_PRESENTATION_FORM_END = 0xFEFF
_LOGICAL_PREFIXES = ("\u0627\u0644", "\u0625\u0644", "\u0622\u0644")
_VISUAL_SUFFIXES = ("\u0644\u0627", "\u0644\u0625", "\u0644\u0622")


def _is_rtl(char: str) -> bool:
    return unicodedata.bidirectional(char) in _RTL_CLASSES


def _arabic_words(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for char in text:
        if _is_rtl(char):
            current.append(char)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return words


def _presentation_forms_are_visual(text: str) -> bool:
    starts: list[str] = []
    in_word = False
    for char in text:
        if _is_rtl(char):
            if not in_word:
                starts.append(char)
                in_word = True
        else:
            in_word = False
    visual = sum(
        "FINAL FORM" in unicodedata.name(char, "")
        or "MEDIAL FORM" in unicodedata.name(char, "")
        for char in starts
    )
    return visual > len(starts) / 2 if starts else False


def arabic_words_look_reversed(text: str) -> bool:
    """Detect visual Arabic without changing correctly logical Arabic.

    Logical definite Arabic words begin with ``ال``; their character-reversed
    representation ends with ``لا``. Presentation Forms have a stronger
    joining-form signal and are handled first.
    """
    has_forms = any(_PRESENTATION_FORM_START <= ord(char) <= _PRESENTATION_FORM_END for char in text)
    if has_forms and _presentation_forms_are_visual(text):
        return True

    words = _arabic_words(unicodedata.normalize("NFKC", text))
    logical = sum(word.startswith(_LOGICAL_PREFIXES) for word in words)
    visual = sum(word.endswith(_VISUAL_SUFFIXES) for word in words)
    return visual > logical and visual > 0


def reconstruct_line_text(text: str) -> str:
    """Normalize a line and reverse each Arabic word only when needed."""
    normalized = unicodedata.normalize("NFKC", text)
    if not arabic_words_look_reversed(text):
        return normalized.strip()

    result: list[str] = []
    word: list[str] = []
    for char in normalized:
        if _is_rtl(char):
            word.append(char)
        else:
            if word:
                result.extend(reversed(word))
                word.clear()
            result.append(char)
    if word:
        result.extend(reversed(word))
    return "".join(result).strip()


# ---------------------------------------------------------------------------
# Word-order fix for visual-LTR PDFs (Chrome / Skia renderer)
# ---------------------------------------------------------------------------


def _dominant_bidi(text: str) -> str:
    """Return 'rtl', 'ltr', or 'neutral' for a string."""
    rtl = sum(1 for c in text if unicodedata.bidirectional(c) in _RTL_CLASSES)
    ltr = sum(1 for c in text if unicodedata.bidirectional(c) in ("L",))
    if rtl == 0 and ltr == 0:
        return "neutral"
    return "rtl" if rtl >= ltr else "ltr"


def spans_have_ltr_visual_order(origin_xs: list[float]) -> bool:
    """Return True when span x-origins increase monotonically (left-to-right).

    This is the signature of a Chrome / Skia PDF that laid Arabic glyphs out
    visually: the leftmost (visually last) word was stored first, so PyMuPDF
    reads them in LTR order — opposite of Arabic reading order.

    A single span has no meaningful trend → returns False.
    We require at least *two* distinct x positions and that the last origin
    is strictly greater than the first (net LTR movement).
    """
    if len(origin_xs) < 2:
        return False
    distinct = [x for i, x in enumerate(origin_xs)
                if i == 0 or x != origin_xs[i - 1]]
    return len(distinct) >= 2 and distinct[-1] > distinct[0]


def fix_arabic_word_order(line_text: str, *, origin_xs: list[float]) -> str:
    """Reverse the word-token order of an Arabic-dominant line if needed.

    Parameters
    ----------
    line_text : str
        Text of the line after ``reconstruct_line_text()`` has already been
        applied (character-level fix done, word-level fix pending).
    origin_xs : list[float]
        X-origins of the PDF spans that make up this line, in the order
        PyMuPDF returned them.

    Returns
    -------
    str
        Text with word-token order reversed when the heuristic fires,
        unchanged otherwise.

    Notes
    -----
    Only applied when:
      1. ``spans_have_ltr_visual_order(origin_xs)`` is True (Chrome-style PDF)
      2. The line is Arabic-dominant (≥ 50 % of alphabetic chars are RTL)

    Mixed Arabic+Latin tokens are reversed as opaque units — their internal
    character order is preserved; only their position in the sequence changes.
    """
    if not spans_have_ltr_visual_order(origin_xs):
        return line_text

    # Only apply to Arabic-dominant lines
    if _dominant_bidi(line_text) != "rtl":
        return line_text

    # Reverse the space-separated token sequence
    tokens = line_text.split(" ")
    return " ".join(reversed(tokens))
