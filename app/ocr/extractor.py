"""
OCR extraction engine — app/ocr/extractor.py

Wraps Tesseract (primary engine) with EasyOCR fallback.
Extracts text, bounding boxes, and per-block confidence scores from
preprocessed images (output of app/ocr/preprocessor.py).

Every extracted block carries:
  - source      : "ocr" (Tesseract) or "ocr_easyocr" (EasyOCR fallback)
  - confidence  : real score from the OCR engine (0.0 – 1.0)
  - label       : structural identifier "b{index}"

Engine selection strategy
--------------------------
1. Try Tesseract (pytesseract.image_to_data).
2. If Tesseract raises an exception OR the mean confidence of results
   is below OCR_CONFIDENCE_THRESHOLD → fall back to EasyOCR.
3. If EasyOCR also fails → raise OCR_EXTRACTION_FAILED.

Error codes (from cahier des charges)
--------------------------------------
- OCR_EXTRACTION_FAILED : both engines failed
- TEXT_NOT_FOUND        : engines ran but returned zero text blocks
- OCR_LOW_CONFIDENCE    : best engine result below minimum threshold

Tesseract configuration (Windows)
-----------------------------------
The Tesseract binary path is read from the environment variable
TESSERACT_CMD, defaulting to the standard Windows installation path.
Set TESSERACT_CMD in your .env or environment to override.

Medical data privacy
--------------------
No OCR text content is ever logged. Only: request_id, engine used,
block count, mean confidence, timing.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any 

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output

from app.models.schemas import ContentItem, ErrorCode, ExtractionResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tesseract binary path (Windows)
# ---------------------------------------------------------------------------

# Read from environment variable if set, otherwise use default Windows path.
# This avoids hardcoding the path and keeps the config portable.
_DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSERACT_CMD: str = os.environ.get("TESSERACT_CMD", _DEFAULT_TESSERACT_PATH)

# Apply the path to pytesseract
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Tesseract language string — Arabic + French + English combined.
# "ara+fra+eng" tells Tesseract to use all three language models simultaneously.
TESSERACT_LANG: str = "ara+fra+eng"

# Tesseract Page Segmentation Mode.
# PSM 6 = "Assume a single uniform block of text."
# Works well for most medical document scans.
TESSERACT_PSM: int = 6

# Minimum mean confidence (0.0 – 1.0) for Tesseract results to be accepted.
# Below this → fall back to EasyOCR.
OCR_CONFIDENCE_THRESHOLD: float = 0.5

# Minimum confidence for a single block to be included in the output.
# Blocks below this are discarded as noise.
BLOCK_MIN_CONFIDENCE: float = 0.3

# Extraction method identifiers written into ContentItem.source
SOURCE_TESSERACT: str = "ocr"
SOURCE_EASYOCR: str = "ocr_easyocr"

# ExtractionResult.extraction_method identifier
EXTRACTION_METHOD_OCR: str = "ocr"

# ---------------------------------------------------------------------------
# Medical label detection (section 5.3)
# ---------------------------------------------------------------------------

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
}


def _is_label_candidate(text: str) -> bool:
    """Check if text looks like a field label (medical keyword or ALL-CAPS header)."""
    normalized = text.lower().strip().rstrip(":")
    if normalized in MEDICAL_LABEL_KEYWORDS:
        return True
    if len(text) < 40 and text.isupper():
        return True
    return False


def _try_reconstruct_table(lines: list[str]) -> str | None:
    """
    Best-effort table reconstruction from OCR text lines.

    Detects tabular patterns (multiple whitespace-separated columns on
    consecutive lines with similar column counts) and reconstructs them
    as tab-separated values.

    Returns the reconstructed table text or None if not tabular.
    """
    import re

    if len(lines) < 2:
        return None

    # Split each line by 2+ whitespace chars to detect columns
    parsed = [re.split(r"\s{2,}", line.strip()) for line in lines if line.strip()]
    if len(parsed) < 2:
        return None

    # Check if most lines have a consistent column count (>= 2 cols)
    col_counts = [len(row) for row in parsed]
    most_common_count = max(set(col_counts), key=col_counts.count)

    if most_common_count < 2:
        return None

    # At least half the lines must match the dominant column count
    matching = sum(1 for c in col_counts if c == most_common_count)
    if matching < len(parsed) / 2:
        return None

    # Reconstruct as TSV
    return "\n".join(["\t".join(row) for row in parsed])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_ocr(
    image: np.ndarray,
    filename: str = "unknown",
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Run OCR on a preprocessed image and return structured content.

    Tries Tesseract first. Falls back to EasyOCR if Tesseract fails
    or produces low-confidence results.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed grayscale or binary image (output of preprocessor.py).
        Must be uint8, single-channel or BGR.
    filename : str
        Original filename — used only for logging.
    request_id : str
        Tracing ID propagated through all log entries.

    Returns
    -------
    ExtractionResult
        Structured result with all extracted text blocks.

    Raises
    ------
    ValueError
        - If no text blocks are found after OCR (TEXT_NOT_FOUND).
        - If best engine confidence is below BLOCK_MIN_CONFIDENCE
          (OCR_LOW_CONFIDENCE).
    RuntimeError
        If both Tesseract and EasyOCR fail to run (OCR_EXTRACTION_FAILED).
    """
    t_start = time.perf_counter()

    logger.info(
        "OCR extraction started",
        extra={"request_id": request_id},
    )

    # --- Attempt Tesseract first ---
    items, engine_used = _try_tesseract(image, request_id=request_id)

    # --- Fall back to EasyOCR if needed ---
    if items is None:
        logger.info(
            "Tesseract failed or low confidence — falling back to EasyOCR",
            extra={"request_id": request_id},
        )
        items, engine_used = _try_easyocr(image, request_id=request_id)

    # --- Both engines failed ---
    if items is None:
        logger.error(
            "Both OCR engines failed",
            extra={
                "request_id": request_id,
                "error_code": ErrorCode.OCR_EXTRACTION_FAILED,
            },
        )
        raise RuntimeError(
            f"[{ErrorCode.OCR_EXTRACTION_FAILED}] "
            "Both Tesseract and EasyOCR failed to process the image."
        )

    # --- No text found ---
    if len(items) == 0:
        logger.warning(
            "OCR produced zero text blocks",
            extra={
                "request_id": request_id,
                "engine": engine_used,
                "error_code": ErrorCode.TEXT_NOT_FOUND,
            },
        )
        raise ValueError(
            f"[{ErrorCode.TEXT_NOT_FOUND}] "
            "OCR found no text in the image. "
            "The document may be blank or contain only graphics."
        )

    # --- Check overall confidence ---
    mean_confidence = sum(item.confidence for item in items) / len(items)
    if mean_confidence < BLOCK_MIN_CONFIDENCE:
        logger.warning(
            "OCR mean confidence %.2f below minimum %.2f",
            mean_confidence,
            BLOCK_MIN_CONFIDENCE,
            extra={
                "request_id": request_id,
                "engine": engine_used,
                "error_code": ErrorCode.OCR_LOW_CONFIDENCE,
            },
        )
        raise ValueError(
            f"[{ErrorCode.OCR_LOW_CONFIDENCE}] "
            f"OCR confidence too low (mean={mean_confidence:.2f}). "
            "Document quality may be insufficient for reliable extraction."
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000

    # --- Best-effort table reconstruction for OCR text ---
    # Group consecutive "value" blocks and check if they form a table
    items = _merge_tabular_blocks(items)

    logger.info(
        "OCR extraction complete: %d blocks, engine=%s, mean_conf=%.2f, %.1f ms",
        len(items),
        engine_used,
        mean_confidence,
        elapsed_ms,
        extra={"request_id": request_id},
    )

    return ExtractionResult(
        pages_count=1,  # OCR processes one image at a time
        extraction_method=EXTRACTION_METHOD_OCR,
        content=items,
    )


# ---------------------------------------------------------------------------
# Internal — Tesseract
# ---------------------------------------------------------------------------


def _try_tesseract(
    image: np.ndarray,
    *,
    request_id: str = "-",
) -> tuple[list[ContentItem] | None, str]:
    """
    Attempt OCR with Tesseract.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8).
    request_id : str
        Tracing ID.

    Returns
    -------
    tuple[list[ContentItem] | None, str]
        (items, engine_name) if successful, or (None, "") if failed.
        Returns (None, "") if:
          - Tesseract binary not found
          - Tesseract raises an exception
          - Mean confidence of results is below OCR_CONFIDENCE_THRESHOLD
    """
    try:
        items = run_tesseract(image, request_id=request_id)
    except Exception as exc:
        logger.warning(
            "Tesseract failed: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        return None, ""

    if not items:
        logger.debug(
            "Tesseract returned 0 blocks",
            extra={"request_id": request_id},
        )
        return None, ""

    mean_conf = sum(item.confidence for item in items) / len(items)
    if mean_conf < OCR_CONFIDENCE_THRESHOLD:
        logger.debug(
            "Tesseract mean confidence %.2f < threshold %.2f — will try EasyOCR",
            mean_conf,
            OCR_CONFIDENCE_THRESHOLD,
            extra={"request_id": request_id},
        )
        return None, ""

    return items, SOURCE_TESSERACT


def _try_easyocr(
    image: np.ndarray,
    *,
    request_id: str = "-",
) -> tuple[list[ContentItem] | None, str]:
    """
    Attempt OCR with EasyOCR.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8).
    request_id : str
        Tracing ID.

    Returns
    -------
    tuple[list[ContentItem] | None, str]
        (items, engine_name) if successful, or (None, "") if failed.
    """
    try:
        items = run_easyocr(image, request_id=request_id)
    except Exception as exc:
        logger.error(
            "EasyOCR failed: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        return None, ""

    return items, SOURCE_EASYOCR


# ---------------------------------------------------------------------------
# Engine wrappers (public — independently testable)
# ---------------------------------------------------------------------------


def run_tesseract(
    image: np.ndarray,
    *,
    lang: str = TESSERACT_LANG,
    psm: int = TESSERACT_PSM,
    request_id: str = "-",
) -> list[ContentItem]:
    """
    Run Tesseract OCR and return per-block ContentItems.

    Uses ``pytesseract.image_to_data()`` which returns a structured dict
    with one entry per recognized word, including:
      - text       : the recognized string
      - conf       : confidence as integer 0–100 (-1 = not a word)
      - left, top  : top-left corner of the word bounding box (pixels)
      - width, height : dimensions of the bounding box

    We group consecutive words into logical blocks by their ``block_num``
    field, then create one ContentItem per block.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8, single-channel or BGR).
    lang : str
        Tesseract language string (e.g. "fra+eng").
    psm : int
        Page Segmentation Mode (6 = single text block).
    request_id : str
        Tracing ID.

    Returns
    -------
    list[ContentItem]
        One ContentItem per non-empty Tesseract block.
        Each item has source="ocr" and confidence from Tesseract (0.0–1.0).

    Raises
    ------
    RuntimeError
        If Tesseract binary is not found or fails to execute.
    """
    # Convert to PIL Image — pytesseract requires PIL or file path
    pil_image = _ndarray_to_pil(image)

    config = f"--psm {psm}"

    try:
        data: dict[str, list[Any]] = pytesseract.image_to_data(
            pil_image,
            lang=lang,
            config=config,
            output_type=Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract binary not found. "
            f"Set TESSERACT_CMD environment variable. "
            f"Current path: {TESSERACT_CMD}"
        ) from exc

    # Group words by block_num to reconstruct logical text blocks
    blocks: dict[int, dict[str, Any]] = {}

    n_words = len(data["text"])
    for i in range(n_words):
        word_text = data["text"][i].strip()
        conf_raw = int(data["conf"][i])

        # conf=-1 means Tesseract detected a layout element, not a word
        # conf=0 means no confidence — both are noise, skip
        if conf_raw <= 0 or not word_text:
            continue

        block_num = data["block_num"][i]
        confidence = conf_raw / 100.0  # Tesseract uses 0–100, we use 0.0–1.0

        if block_num not in blocks:
            blocks[block_num] = {
                "words": [],
                "confidences": [],
                "left": data["left"][i],
                "top": data["top"][i],
                "right": data["left"][i] + data["width"][i],
                "bottom": data["top"][i] + data["height"][i],
            }
        else:
            # Expand bounding box to include this word
            blocks[block_num]["right"] = max(
                blocks[block_num]["right"],
                data["left"][i] + data["width"][i],
            )
            blocks[block_num]["bottom"] = max(
                blocks[block_num]["bottom"],
                data["top"][i] + data["height"][i],
            )

        blocks[block_num]["words"].append(word_text)
        blocks[block_num]["confidences"].append(confidence)

    # Build ContentItems — one per Tesseract block
    items: list[ContentItem] = []
    for block_index, (_, block_data) in enumerate(blocks.items()):
        block_text = " ".join(block_data["words"])
        block_confidence = sum(block_data["confidences"]) / len(block_data["confidences"])

        # Skip blocks below the minimum confidence threshold
        if block_confidence < BLOCK_MIN_CONFIDENCE:
            continue

        bbox = (
            float(block_data["left"]),
            float(block_data["top"]),
            float(block_data["right"]),
            float(block_data["bottom"]),
        )
        if ":" in block_text:
            parts = block_text.split(":", 1)
            label_part = parts[0].strip()
            value_text = parts[1].strip()
            
            if label_part:
                items.append(ContentItem(
                    type="label",
                    text=label_part + ":",
                    page=0,
                    bbox=bbox,
                    confidence=round(block_confidence, 4),
                    source=SOURCE_TESSERACT,
                ))
            if value_text:
                items.append(ContentItem(
                    type="value",
                    text=value_text,
                    page=0,
                    bbox=bbox,
                    confidence=round(block_confidence, 4),
                    source=SOURCE_TESSERACT,
                ))
        else:
            ctype = "label" if _is_label_candidate(block_text) else "value"
            items.append(
                ContentItem(
                    type=ctype,
                    text=block_text,
                    page=0,
                    bbox=bbox,
                    confidence=round(block_confidence, 4),
                    source=SOURCE_TESSERACT,
                )
            )

    logger.debug(
        "Tesseract: %d blocks extracted",
        len(items),
        extra={"request_id": request_id},
    )

    return items


def run_easyocr(
    image: np.ndarray,
    *,
    langs: list[str] | None = None,
    request_id: str = "-",
) -> list[ContentItem]:
    """
    Run EasyOCR and return per-block ContentItems.

    EasyOCR's ``readtext()`` returns a list of detections, each being:
        (bbox, text, confidence)

    Where bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] — four corner points
    of the text region (not necessarily axis-aligned).

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8).
    langs : list[str], optional
        Language codes for EasyOCR. Defaults to ["ar", "fr", "en"].
    request_id : str
        Tracing ID.

    Returns
    -------
    list[ContentItem]
        One ContentItem per EasyOCR detection above BLOCK_MIN_CONFIDENCE.
        Each item has source="ocr_easyocr" and confidence from EasyOCR (0.0–1.0).

    Notes
    -----
    EasyOCR loads its neural network model on first call — this can take
    5–10 seconds. Subsequent calls on the same Reader instance are fast.
    We use a module-level cached Reader to avoid reloading on each call.
    """
    import easyocr  # Imported here to defer the heavy model loading

    if langs is None:
        langs = ["ar", "fr", "en"]

    # Use a cached Reader instance (module-level) to avoid reloading
    # the neural network model on every call
    reader = _get_easyocr_reader(langs)

    # EasyOCR accepts numpy arrays directly
    results: list[tuple[Any, str, float]] = reader.readtext(image)

    items: list[ContentItem] = []
    for block_index, (bbox, text, confidence) in enumerate(results):
        text = text.strip()
        if not text or confidence < BLOCK_MIN_CONFIDENCE:
            continue

        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        rect_bbox = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
        
        if ":" in text:
            parts = text.split(":", 1)
            label_part = parts[0].strip()
            value_text = parts[1].strip()
            
            if label_part:
                items.append(ContentItem(
                    type="label",
                    text=label_part + ":",
                    page=0,
                    bbox=rect_bbox,
                    confidence=round(float(confidence), 4),
                    source=SOURCE_EASYOCR,
                ))
            if value_text:
                items.append(ContentItem(
                    type="value",
                    text=value_text,
                    page=0,
                    bbox=rect_bbox,
                    confidence=round(float(confidence), 4),
                    source=SOURCE_EASYOCR,
                ))
        else:
            ctype = "label" if _is_label_candidate(text) else "value"
            items.append(
                ContentItem(
                    type=ctype,
                    text=text,
                    page=0,
                    bbox=rect_bbox,
                    confidence=round(float(confidence), 4),
                    source=SOURCE_EASYOCR,
                )
            )

    logger.debug(
        "EasyOCR: %d blocks extracted",
        len(items),
        extra={"request_id": request_id},
    )

    return items


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


# Module-level cache for EasyOCR Reader instances, keyed by language tuple.
# EasyOCR loads a neural network model on Reader creation (~5–10s).
# Caching avoids reloading on every request.
_easyocr_reader_cache: dict[tuple[str, ...], Any] = {}


def _get_easyocr_reader(langs: list[str]) -> Any:
    """
    Return a cached EasyOCR Reader for the given languages.

    Creates a new Reader on first call for a language combination,
    then returns the cached instance on subsequent calls.

    Parameters
    ----------
    langs : list[str]
        Language codes (e.g. ["ar", "fr", "en"]).

    Returns
    -------
    easyocr.Reader
        Cached or newly created reader instance.
    """
    import easyocr

    key = tuple(sorted(langs))
    if key not in _easyocr_reader_cache:
        logger.info("Loading EasyOCR model for languages: %s", list(key))
        # gpu=False: use CPU — safer for server environments without GPU
        _easyocr_reader_cache[key] = easyocr.Reader(list(key), gpu=False)
    return _easyocr_reader_cache[key]


def _ndarray_to_pil(image: np.ndarray) -> Image.Image:
    """
    Convert an OpenCV numpy array to a PIL Image for pytesseract.

    pytesseract accepts PIL Images or file paths. We always pass PIL
    to avoid writing temporary files to disk.

    Parameters
    ----------
    image : np.ndarray
        uint8 image (grayscale or BGR).

    Returns
    -------
    PIL.Image.Image
        Equivalent PIL image.
    """
    if image.ndim == 2:
        # Grayscale
        return Image.fromarray(image, mode="L")

    # BGR → RGB for PIL
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _merge_tabular_blocks(items: list[ContentItem]) -> list[ContentItem]:
    """
    Best-effort table reconstruction for OCR text.

    Scans consecutive "value"-typed blocks. If 3+ consecutive value blocks
    look tabular (detected by _try_reconstruct_table), they are merged
    into a single "table"-typed ContentItem.

    Non-tabular blocks and label/table blocks pass through unchanged.

    Parameters
    ----------
    items : list[ContentItem]
        Original OCR-extracted items.

    Returns
    -------
    list[ContentItem]
        Items with tabular runs merged into table blocks.
    """
    if len(items) < 3:
        return items

    result: list[ContentItem] = []
    run: list[ContentItem] = []  # consecutive "value" blocks

    def _flush_run() -> None:
        """Flush accumulated value-block run, merging if tabular."""
        if len(run) >= 3:
            lines = [item.text for item in run]
            table_text = _try_reconstruct_table(lines)
            if table_text is not None:
                # Merge into a single table block
                avg_conf = sum(it.confidence for it in run) / len(run)
                result.append(ContentItem(
                    type="table",
                    text=table_text,
                    page=run[0].page,
                    bbox=run[0].bbox,
                    confidence=round(avg_conf, 4),
                    source=run[0].source,
                ))
                run.clear()
                return
        # Not tabular → emit individually
        result.extend(run)
        run.clear()

    for item in items:
        if item.type == "value":
            run.append(item)
        else:
            _flush_run()
            result.append(item)

    _flush_run()
    return result
