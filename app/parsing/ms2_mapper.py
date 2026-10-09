"""
MS2 Format Mapper — app/parsing/ms2_mapper.py

Converts raw structured extraction results (ExtractionResult) into the exact
payload format required by the MS2 translation service (POST /translate/structured).

Enhancements:
  - Preserves privacy: fields under non-translatable headers (Nom, Date, etc.) are excluded
  - Handles handwritten medical prescriptions: unlabelled medication lines and dosages
    are routed to "prescription"
  - Handles unlabelled doctor notes: routed to "notes"
  - Preserves complete layout metadata (_metadata.blocks) for MS3 document reconstruction
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.models.schemas import ExtractionResult
from app.parsing.label_mapper import (
    DEFAULT_TRANSLATABLE_KEYS,
    is_non_translatable_label,
    map_label,
)

logger = logging.getLogger(__name__)

_EXCLUDED_SENTINEL = "__EXCLUDED__"

# Regex detecting medication units, dosage forms, and prescription instructions
_PRESCRIPTION_REGEX = re.compile(
    r"\b(mg|mcg|ml|cp|comp|comprim[eé]s?|g[eé]lules?|g[eé]l|sachets?|flacons?|ampoules?|sirop|"
    r"fois\/j|fois\/jour|par\s+jour|pendant\s+\d+\s*jours?|matin\s+et\s+soir|posologie|ordonnance|gouttes?|inj|"
    r"dose|injection)\b|"
    r"(\b[0-9]+[.,]?[0-9]*\s*(mg|mcg|g|ml|cp|gélule|sachet)\b)|"
    r"(جرعة|أقراص|قرص|كبسولة|ملغ|مل|غرام|مرتين|مرات|وصفة|دواء)",
    re.IGNORECASE,
)

# Unlabelled lines that are identity / date data and must never reach translation
_NON_TRANSLATABLE_TEXT_REGEX = re.compile(
    r"\b\d{1,2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{2,4}\b"  # 12/04/2026
    r"|^\s*(dr|docteur|doctor|pr|professeur)\b\.?"  # Dr. Martin
    r"|^\s*(د\.|الدكتور|الدكتورة|الأستاذ)",
    re.IGNORECASE,
)


def _is_non_translatable_text(text: str) -> bool:
    return bool(_NON_TRANSLATABLE_TEXT_REGEX.search(text))


def map_to_ms2_format(
    extraction_result: ExtractionResult,
    request_id: str,
    source_language: str,
    target_language: str,
) -> dict[str, Any]:
    """
    Convert extraction results to the MS2 translation envelope.

    Parameters
    ----------
    extraction_result : ExtractionResult
        Raw extraction result containing extracted blocks (label, value, table).
    request_id : str
        Tracing ID.
    source_language : str
        Source language code (e.g. "fr", "ar").
    target_language : str
        Target language code for translation (e.g. "en").

    Returns
    -------
    dict[str, Any]
        Flat dictionary compliant with the MS2 translation API contract.
    """
    ms2_content: dict[str, str] = {}
    current_mapped_key: str | None = None

    is_handwritten_doc = extraction_result.extraction_method == "ocr_trocr"

    # Check if there are any recognized translatable labels in the entire document
    has_any_translatable_label = any(
        item.type == "label" and map_label(item.text) is not None
        for item in extraction_result.content
    )

    for item in extraction_result.content:
        if item.type == "label":
            # 1. Check if explicitly non-translatable (Nom, Date, Médecin, etc.)
            if is_non_translatable_label(item.text):
                current_mapped_key = _EXCLUDED_SENTINEL
                continue

            # 2. Check if recognized translatable medical header (Diagnostic, Traitement...)
            mapped = map_label(item.text)
            if mapped:
                current_mapped_key = mapped
            else:
                # Unmapped label (e.g. handwritten line ending with colon or drug name with colon)
                clean_text = item.text.rstrip(":").strip()
                if _PRESCRIPTION_REGEX.search(item.text):
                    current_mapped_key = "prescription"
                    if "prescription" in ms2_content:
                        ms2_content["prescription"] += f"\n{clean_text}"
                    else:
                        ms2_content["prescription"] = clean_text
                elif is_handwritten_doc or not has_any_translatable_label:
                    current_mapped_key = "notes"
                    if "notes" in ms2_content:
                        ms2_content["notes"] += f"\n{clean_text}"
                    else:
                        ms2_content["notes"] = clean_text
                else:
                    current_mapped_key = None

        elif item.type == "value":
            # If under an excluded header (e.g. patient name, date), skip
            if current_mapped_key == _EXCLUDED_SENTINEL:
                continue

            # If under an active valid label (e.g. diagnosis, treatment)
            if current_mapped_key and current_mapped_key in DEFAULT_TRANSLATABLE_KEYS:
                # If we encounter an explicit prescription item while under notes, switch to prescription
                if current_mapped_key == "notes" and _PRESCRIPTION_REGEX.search(item.text):
                    current_mapped_key = "prescription"

                if current_mapped_key in ms2_content:
                    ms2_content[current_mapped_key] += f"\n{item.text}"
                else:
                    ms2_content[current_mapped_key] = item.text

            # If unlabelled value (no preceding label)
            elif current_mapped_key is None:
                if _is_non_translatable_text(item.text):
                    continue
                if _PRESCRIPTION_REGEX.search(item.text):
                    target_key = "prescription"
                elif is_handwritten_doc or not has_any_translatable_label:
                    target_key = "notes"
                else:
                    target_key = None

                if target_key and target_key in DEFAULT_TRANSLATABLE_KEYS:
                    current_mapped_key = target_key
                    if target_key in ms2_content:
                        ms2_content[target_key] += f"\n{item.text}"
                    else:
                        ms2_content[target_key] = item.text

        # Tables are preserved in _metadata for MS3 and not sent to MS2 content

    logger.info(
        "Mapped %d MS2 fields from %d extraction items",
        len(ms2_content),
        len(extraction_result.content),
        extra={"request_id": request_id},
    )

    # Build metadata for MS3 visual layout reconstruction
    metadata = {
        "pages_count": extraction_result.pages_count,
        "extraction_method": extraction_result.extraction_method,
        "blocks": [item.model_dump() for item in extraction_result.content],
    }

    return {
        "request_id": request_id,
        "data_type": "structured",
        "source_language": source_language,
        "target_language": target_language,
        "content": ms2_content,
        "_metadata": metadata,
    }
