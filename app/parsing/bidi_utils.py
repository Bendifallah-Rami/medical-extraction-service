"""Conservative Arabic logical-order reconstruction for native PDF text."""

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
