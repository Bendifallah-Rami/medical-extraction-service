"""
Label/value classification — app/parsing/label_value_extractor.py

Single source of truth for classifying raw text blocks into "label"
or "value" ContentItems.  Used by both the native PDF extractor and
the OCR extractor so the heuristic logic is never duplicated.

Classification strategy (applied in order)
------------------------------------------
1. **Colon split** — if the text contains a colon, the left part is
   emitted as ``type="label"`` and the right part as ``type="value"``.
2. **Medical keyword match** — short text that matches a known medical
   field header (section 5.3: nom, diagnostic, traitement …) is
   labelled ``type="label"``.
3. **ALL-CAPS header** — short text (< 40 chars) in all-uppercase is
   treated as a section header → ``type="label"``.
4. **Fallback** — everything else becomes ``type="value"``.
"""

from __future__ import annotations

from app.models.schemas import ContentItem


# ---------------------------------------------------------------------------
# Medical label keywords (section 5.3)
# ---------------------------------------------------------------------------

# Common medical-document labels (French / English / Arabic transliterations).
# Used to detect short stand-alone text blocks that are field headers even when
# they do not contain a colon.  All comparisons are case-insensitive.
MEDICAL_LABEL_KEYWORDS: set[str] = {
    # --- French ---
    "nom", "prénom", "prenom", "date de naissance", "sexe", "âge", "age",
    "adresse", "téléphone", "telephone", "tel",
    "diagnostic", "diagnostique", "traitement", "posologie",
    "ordonnance", "prescription", "médecin", "medecin", "docteur",
    "patient", "numéro", "numero", "n° dossier", "n°",
    "date", "résultat", "resultat", "résultats", "resultats",
    "antécédents", "antecedents", "allergie", "allergies",
    "observation", "observations", "examen", "examens",
    "analyse", "analyses", "biologie", "radiologie",
    "groupe sanguin", "poids", "taille", "tension",
    "motif de consultation", "motif",
    # --- English ---
    "name", "first name", "last name", "date of birth", "dob", "gender",
    "address", "phone", "diagnosis", "treatment", "dosage",
    "doctor", "physician", "result", "results",
    "history", "allergy", "allergies",
    "weight", "height", "blood pressure",
    # --- Arabic ---
    "الاسم", "اللقب", "تاريخ الميلاد", "العمر", "الجنس",
    "العنوان", "الهاتف", "رقم الهاتف",
    "التشخيص", "العلاج", "الوصفة", "الطبيب",
    "المريض", "رقم الملف", "التاريخ", "النتيجة", "النتائج",
    "السوابق", "حساسية", "الملاحظات", "الفحص",
    "التحليل", "الوزن", "الطول", "الضغط",
}


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def is_label_candidate(text: str) -> bool:
    """
    Determine whether a text block is likely a field label (header).

    Heuristics applied (in order):
      1. Exact match against MEDICAL_LABEL_KEYWORDS (case-insensitive).
      2. Short text (< 40 chars) that is ALL-CAPS — common for section headers.
      3. Text that ends with a colon (already handled upstream, but fallback).

    Parameters
    ----------
    text : str
        Stripped text of a block.

    Returns
    -------
    bool
        True if the text looks like a field label.
    """
    normalized = text.lower().strip().rstrip(":")
    if normalized in MEDICAL_LABEL_KEYWORDS:
        return True
    if len(text) < 40 and text.isupper():
        return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _find_split(text: str) -> tuple[str, str, str] | None:
    """Find a valid label-value split in the text. Returns (label, sep, value).

    Colon-split guards
    ------------------
    A bare ':' in Arabic prose does NOT signal a label/value boundary —
    Arabic uses ':' as a sentence-ending punctuation (like a question mark).
    We refuse the split when either:
      * The colon is at the very end of the text (no value after it), or
      * The left side is longer than 80 chars (it's a sentence, not a label).
    """
    if ":" in text:
        parts = text.split(":", 1)
        label_candidate = parts[0].strip()
        value_candidate = parts[1].strip()
        # Reject: colon at end of string (nothing after it)
        if not value_candidate:
            return None
        # Reject: left side is too long to be a label (Arabic prose)
        if len(label_candidate) > 80:
            return None
        return label_candidate, ":", value_candidate

    if " = " in text:
        parts = text.split(" = ", 1)
        return parts[0].strip(), "=", parts[1].strip()

    # Conditional separators (only split if left side is a known label)
    for sep in [" - ", " – ", " -> ", " → ", " > ", "-", "–", ">"]:
        if sep in text:
            parts = text.split(sep, 1)
            candidate = parts[0].strip().lower()
            if candidate in MEDICAL_LABEL_KEYWORDS:
                return parts[0].strip(), sep.strip(), parts[1].strip()

    return None


def classify_block(
    text: str,
    *,
    bbox: tuple[float, float, float, float] | None,
    page: int,
    confidence: float,
    source: str,
) -> list[ContentItem]:
    """
    Classify a raw text block into label and/or value ContentItems.

    If the text contains a colon it is split into a label item
    (left of the colon) and a value item (right of the colon).
    Otherwise the full text becomes either a label or a value
    depending on :func:`is_label_candidate`.

    Parameters
    ----------
    text : str
        The raw extracted text of the block (already stripped).
    bbox : tuple or None
        (x0, y0, x1, y1) bounding box.
    page : int
        0-indexed page number.
    confidence : float
        Confidence score (0.0–1.0).
    source : str
        Extraction method identifier ("native", "ocr", "ocr_easyocr").

    Returns
    -------
    list[ContentItem]
        One or two items: [label, value] when a colon is present,
        or a single [label] or [value] otherwise.
        Returns an empty list if `text` is empty after stripping.
    """
    text = text.strip()
    if not text:
        return []

    items: list[ContentItem] = []

    split_result = _find_split(text)
    if split_result:
        label_part, sep, value_text = split_result

        if label_part:
            items.append(ContentItem(
                type="label",
                text=f"{label_part}{sep}",
                page=page,
                bbox=bbox,
                confidence=confidence,
                source=source,
            ))
        if value_text:
            items.append(ContentItem(
                type="value",
                text=value_text,
                page=page,
                bbox=bbox,
                confidence=confidence,
                source=source,
            ))
    else:
        ctype = "label" if is_label_candidate(text) else "value"
        items.append(ContentItem(
            type=ctype,
            text=text,
            page=page,
            bbox=bbox,
            confidence=confidence,
            source=source,
        ))

    return items
