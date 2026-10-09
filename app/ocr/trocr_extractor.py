"""
TrOCR handwritten text recognition engine — app/ocr/trocr_extractor.py

Implements Transformer-based Handwritten Text Recognition (HTR) using
Microsoft TrOCR (Vision Transformer encoder + RoBERTa language model decoder)
and specialized Arabic HTR checkpoints.

Specialized for handwritten medical prescriptions (ordonnances), doctor notes,
and cursive handwriting where traditional OCR engines (Tesseract / EasyOCR) fail.

TrOCR recognises ONE text line at a time, so the quality of the result is
dominated by the quality of line segmentation. The segmenter here is
resolution-independent (it analyses a normalised working copy of the image and
maps boxes back) and works on photos, not only clean scans:

  1. Background normalisation (morphological closing) removes uneven lighting,
     paper texture and shadows; ink = pixels darker than their local paper.
  2. Long table borders / margins / ruled lines are removed.
  3. Text lines are found from the horizontal projection profile of the ink,
     with touching lines split at the profile valley.
  4. Inside every line, words are grouped horizontally (gaps larger than the
     line height start a new segment, e.g. table columns).
  5. Each line crop is background-flattened to a clean white page before it is
     handed to TrOCR.

Key Features:
  - Language-aware routing (Latin TrOCR vs Arabic TrOCR)
  - Bi-directional Unicode normalization for Arabic handwriting
  - Natural reading order sorting (LTR / RTL)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from app.models.schemas import ContentItem, ErrorCode, ExtractionResult
from app.parsing.label_value_extractor import classify_block
from app.parsing.table_extractor import merge_tabular_blocks as _merge_tabular_blocks
from app.parsing.bidi_utils import reconstruct_line_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration & Environment
# ---------------------------------------------------------------------------

# Default Latin model (French/English doctor handwriting)
TROCR_MODEL_NAME: str = os.environ.get(
    "TROCR_MODEL_NAME", "microsoft/trocr-base-handwritten"
)

# Arabic handwriting checkpoint
TROCR_ARABIC_MODEL_NAME: str = os.environ.get(
    "TROCR_ARABIC_MODEL_NAME", "RayR1/trocr-base-arabic-handwritten"
)

# Inference batch size for line crops (higher = faster if memory allows)
TROCR_BATCH_SIZE: int = int(os.environ.get("TROCR_BATCH_SIZE", "4"))

# Maximum new tokens to generate per line
TROCR_MAX_TOKENS: int = int(os.environ.get("TROCR_MAX_TOKENS", "64"))

# Minimum confidence score (0.0 - 1.0) to keep a recognized block
TROCR_MIN_CONFIDENCE: float = float(os.environ.get("TROCR_MIN_CONFIDENCE", "0.20"))

# Legacy absolute split height used as default by ``_split_tall_box``.
MAX_LINE_HEIGHT_SPLIT: int = int(os.environ.get("TROCR_MAX_LINE_HEIGHT", "65"))

# Width (px) of the normalised working copy used for segmentation.
# Images wider than this are analysed downscaled; boxes are mapped back.
SEGMENT_WORK_WIDTH: int = 1100

# Minimum background-vs-ink contrast (0-255) for a pixel to count as ink.
INK_MIN_CONTRAST: int = 20

# Extraction identifiers
SOURCE_TROCR: str = "ocr_trocr"
EXTRACTION_METHOD_TROCR: str = "ocr_trocr"


# ---------------------------------------------------------------------------
# Model Caching (Singleton)
# ---------------------------------------------------------------------------

_trocr_bundle_cache: dict[str, tuple[Any, Any, str]] = {}


def get_trocr_bundle(model_name: str | None = None) -> tuple[Any, Any, str]:
    """
    Get or load the cached TrOCR processor and model on the best available device.

    Parameters
    ----------
    model_name : str, optional
        Hugging Face model ID. Defaults to TROCR_MODEL_NAME.

    Returns
    -------
    tuple[TrOCRProcessor, VisionEncoderDecoderModel, str]
        (processor, model, device)
    """
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    name = model_name or TROCR_MODEL_NAME

    if name in _trocr_bundle_cache:
        return _trocr_bundle_cache[name]

    logger.info("Loading TrOCR model '%s'...", name)
    t0 = time.perf_counter()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = TrOCRProcessor.from_pretrained(name)
    model = VisionEncoderDecoderModel.from_pretrained(name)
    model.to(device)
    model.eval()

    logger.info(
        "TrOCR model '%s' loaded in %.2fs on device '%s'",
        name,
        time.perf_counter() - t0,
        device,
    )

    _trocr_bundle_cache[name] = (processor, model, device)
    return processor, model, device


def resolve_trocr_model(lang: str = "auto", model_name: str | None = None) -> str:
    """
    Resolve the appropriate TrOCR model checkpoint based on language.

    Parameters
    ----------
    lang : str
        Language code ("auto", "fr", "en", "ar", etc.).
    model_name : str, optional
        Explicit model override if provided.

    Returns
    -------
    str
        Hugging Face model checkpoint identifier.
    """
    if model_name:
        return model_name

    lang_clean = (lang or "auto").strip().lower()
    if lang_clean in ("ar", "ara", "arabic"):
        return TROCR_ARABIC_MODEL_NAME

    return TROCR_MODEL_NAME


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def _paper_background(gray: np.ndarray) -> np.ndarray:
    """
    Estimate the local paper brightness.

    Ink strokes are thin and dark, so a morphological closing larger than the
    stroke width erases them and leaves only the paper (incl. lighting
    gradients). Step edges (paper -> table) survive closing, so they do not
    show up as ink.
    """
    k = _odd(max(15, int(0.02 * max(gray.shape[:2]))))
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(blur, cv2.MORPH_CLOSE, kernel)


def _flatten_background(gray: np.ndarray) -> np.ndarray:
    """Divide by the paper background -> white page, dark ink, even lighting."""
    bg = _paper_background(gray)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def _page_mask(gray: np.ndarray) -> np.ndarray | None:
    """
    Mask (255 = paper) of the sheet when it sits on a darker surface (photo of a
    page on a table / desk / scanner bed). Returns None for full-page scans and
    crops, where there is nothing to exclude.
    """
    h, w = gray.shape[:2]
    bg = _paper_background(gray)
    _, bright = cv2.threshold(bg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    ratio = cv2.contourArea(largest) / float(w * h)
    if not (0.25 < ratio < 0.97):
        return None

    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(largest), 255)
    margin = _odd(max(3, int(0.012 * w)))
    return cv2.erode(mask, np.ones((margin, margin), np.uint8))


def _ink_mask(gray: np.ndarray, page: np.ndarray | None = None) -> np.ndarray:
    """
    Binary uint8 mask (255 = ink) independent of absolute brightness.

    When ``page`` is given, the ink threshold is tuned on the paper only and
    everything outside the sheet (wood grain, desk, scanner edge) is ignored.
    """
    bg = _paper_background(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    diff = cv2.subtract(bg, blur)
    if page is not None:
        diff = cv2.bitwise_and(diff, page)

    if int(diff.max()) < INK_MIN_CONTRAST:
        return np.zeros_like(gray)

    samples = diff[page > 0] if page is not None else diff.ravel()
    otsu, _ = cv2.threshold(
        samples.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    thr = max(INK_MIN_CONTRAST, int(0.7 * otsu))
    _, ink = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    return ink


def _remove_vertical_lines(thresh: np.ndarray, min_length: int = 30) -> np.ndarray:
    """
    Remove vertical lines (e.g. table borders, stamp margins) from binary image.
    Prevents vertical lines from bridging horizontal text lines into giant boxes.
    """
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_length))
    vert_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)
    return cv2.subtract(thresh, vert_lines)


def _remove_horizontal_rules(thresh: np.ndarray, min_width_ratio: float = 0.75) -> np.ndarray:
    """
    Remove full-width printed horizontal rules (e.g. notebook lines, prescription pad rules).
    """
    img_w = thresh.shape[1]
    rule_w = max(40, int(img_w * min_width_ratio))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (rule_w, 1))
    horiz_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)
    return cv2.subtract(thresh, horiz_lines)


def _drop_specks(ink: np.ndarray) -> np.ndarray:
    """Remove tiny connected components and page-sized frames."""
    h, w = ink.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return ink

    min_area = max(6, int(1.2e-5 * w * h))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    # page-sized frames (scan border, folder edge)
    frame = (stats[:, cv2.CC_STAT_WIDTH] > 0.9 * w) & (stats[:, cv2.CC_STAT_HEIGHT] > 0.9 * h)
    keep &= ~frame

    lut = keep.astype(np.uint8) * 255
    return lut[labels]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index runs where a 1-D boolean mask is True."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def _split_tall_box(
    thresh: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    max_h: int = MAX_LINE_HEIGHT_SPLIT,
) -> list[tuple[int, int, int, int]]:
    """
    Recursively split overly tall bounding boxes using horizontal projection profiles.

    When adjacent handwritten lines touch or overlap (ascenders/descenders),
    morphological dilation merges them into one box. We compute row-wise pixel
    densities to locate the horizontal valley (gap between lines) and split the box.
    """
    if h <= max_h or h < 35:
        return [(x, y, w, h)]

    crop = thresh[y : y + h, x : x + w]
    if crop.size == 0:
        return [(x, y, w, h)]

    # Horizontal projection profile: sum foreground pixels per row
    row_sums = np.sum(crop > 0, axis=1)

    # Search for valley in the middle 60% of the vertical span
    min_cut = int(h * 0.22)
    max_cut = int(h * 0.78)

    if min_cut >= max_cut:
        return [(x, y, w, h)]

    sub_profile = row_sums[min_cut:max_cut]
    min_val = np.min(sub_profile)
    mean_val = np.mean(row_sums)

    # A valid valley should be significantly lower than the average stroke mass
    if min_val <= mean_val * 0.45 or min_val == 0:
        # Find position of lowest valley
        valley_idx = int(np.argmin(sub_profile)) + min_cut

        # Split into top and bottom
        box1 = (x, y, w, valley_idx)
        box2 = (x, y + valley_idx, w, h - valley_idx)

        # Recursively check if sub-boxes need further splitting
        result: list[tuple[int, int, int, int]] = []
        for bx, by, bw, bh in (box1, box2):
            if bh > max_h and bh >= 40:
                result.extend(_split_tall_box(thresh, bx, by, bw, bh, max_h))
            else:
                result.append((bx, by, bw, bh))
        return result

    return [(x, y, w, h)]


# ---------------------------------------------------------------------------
# Line Segmentation
# ---------------------------------------------------------------------------


def segment_lines(
    image: np.ndarray,
    is_rtl: bool = False,
    max_box_height: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """
    Detect text lines / handwritten segments in an image.

    The result does not depend on image resolution: segmentation runs on a
    copy normalised to ``SEGMENT_WORK_WIDTH`` and boxes are mapped back to the
    coordinates of ``image``.

    Parameters
    ----------
    image : np.ndarray
        uint8 image (BGR or single-channel grayscale).
    is_rtl : bool
        If True, order segments right-to-left within a line (Arabic).
    max_box_height : int, optional
        Force splitting of bands taller than this many *working-scale* pixels.
        By default the limit is derived from the median line height.

    Returns
    -------
    list[tuple[int, int, int, int]]
        Bounding boxes (x, y, width, height) in natural reading order.
        A single full-image box is returned when no ink is found.
    """
    gray = _to_gray(image)
    img_h, img_w = gray.shape[:2]

    scale = 1.0
    work = gray
    if img_w > SEGMENT_WORK_WIDTH:
        scale = SEGMENT_WORK_WIDTH / img_w
        work = cv2.resize(
            gray,
            (SEGMENT_WORK_WIDTH, max(1, int(round(img_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    wh, ww = work.shape[:2]

    # 1. Ink mask, independent of lighting / paper colour; ignores the surface
    #    the sheet lies on (photo of a page on a table)
    ink = _ink_mask(work, _page_mask(work))
    if not ink.any():
        return [(0, 0, img_w, img_h)]

    # 2. Strip long table borders / margins / ruled lines (never cursive strokes:
    #    a vertical run must be a large fraction of the page to count as a border)
    ink = _remove_vertical_lines(ink, min_length=max(40, int(0.12 * wh)))
    ink = _remove_horizontal_rules(ink, min_width_ratio=0.75)
    ink = _drop_specks(ink)
    if not ink.any():
        return [(0, 0, img_w, img_h)]

    # 3. Text lines from the horizontal projection profile
    rows = (ink > 0).sum(axis=1).astype(np.float32)
    rows = np.convolve(rows, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    bands = [b for b in _runs(rows > max(2.0, 0.004 * ww)) if b[1] - b[0] >= 6]
    if not bands:
        return [(0, 0, img_w, img_h)]

    heights = [b[1] - b[0] for b in bands]
    big = [h for h in heights if h >= 10]
    h_med = int(np.median(big if big else heights))

    # merge bands separated by a hair-line gap (i-dots, accents, broken strokes)
    merged: list[list[int]] = [list(bands[0])]
    gap_tol = max(2, int(0.2 * h_med))
    for start, end in bands[1:]:
        if start - merged[-1][1] <= gap_tol:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    # split bands made of touching lines
    max_h = max_box_height if max_box_height else int(1.6 * h_med)
    line_bands: list[tuple[int, int]] = []
    for start, end in merged:
        for _, by, _, bh in _split_tall_box(ink, 0, start, ww, end - start, max_h):
            line_bands.append((by, by + bh))

    # 4. Assign every connected stroke to a line by its centroid. Hard row cuts
    #    would slice cursive descenders / ascenders that reach into the next
    #    line; whole strokes stay with the line they belong to.
    n_comp, labels, _, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cy = centroids[:, 1]
    starts = np.array([a for a, _ in line_bands], dtype=np.float32)
    ends = np.array([b for _, b in line_bands], dtype=np.float32)
    centers = (starts + ends) / 2.0
    inside = (cy[:, None] >= starts[None, :]) & (cy[:, None] < ends[None, :])
    nearest = np.abs(centers[None, :] - cy[:, None]).argmin(axis=1)
    comp_band = np.where(inside.any(axis=1), inside.argmax(axis=1), nearest)
    # strokes far from every line are noise (stamps, smudges)
    dist_out = np.minimum(np.abs(cy[:, None] - starts[None, :]), np.abs(cy[:, None] - ends[None, :])).min(axis=1)
    comp_band = np.where(inside.any(axis=1) | (dist_out <= h_med), comp_band, -1)

    # 5. Group words inside each line; large gaps (table columns) start a new segment
    kernel_w = max(9, int(1.8 * h_med))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    inv = 1.0 / scale

    ordered: list[tuple[int, int, int, int]] = []
    for band_idx in range(len(line_bands)):
        member = comp_band == band_idx
        member[0] = False
        if not member.any():
            continue
        full = member[labels].astype(np.uint8) * 255
        rows_idx = np.flatnonzero(full.any(axis=1))
        if len(rows_idx) == 0:
            continue
        y0, y1 = int(rows_idx[0]), int(rows_idx[-1]) + 1
        band = full[y0:y1]
        dil = cv2.dilate(band, h_kernel)
        contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        line_boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, _, w, _ = cv2.boundingRect(cnt)
            sub = band[:, x : x + w]
            ys = np.flatnonzero(sub.any(axis=1))
            if len(ys) == 0:
                continue
            ty0, ty1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
            if w < 8 or (ty1 - ty0) < 5 or int((sub > 0).sum()) < 25:
                continue

            ox0 = max(0, int(x * inv))
            oy0 = max(0, int(ty0 * inv))
            ox1 = min(img_w, int(round((x + w) * inv)))
            oy1 = min(img_h, int(round(ty1 * inv)))
            if ox1 > ox0 and oy1 > oy0:
                line_boxes.append((ox0, oy0, ox1 - ox0, oy1 - oy0))

        line_boxes.sort(key=lambda b: b[0], reverse=is_rtl)
        ordered.extend(line_boxes)

    return ordered if ordered else [(0, 0, img_w, img_h)]


def _sort_reading_order(
    boxes: list[tuple[int, int, int, int]],
    band_tolerance: int = 16,
    is_rtl: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Sort bounding boxes top-to-bottom, and left-to-right (or right-to-left for Arabic)."""
    if not boxes:
        return []

    # Sort initially by vertical position y
    boxes_by_y = sorted(boxes, key=lambda b: b[1])

    lines: list[list[tuple[int, int, int, int]]] = []
    current_line: list[tuple[int, int, int, int]] = [boxes_by_y[0]]

    for box in boxes_by_y[1:]:
        last_box = current_line[-1]
        # Cluster boxes that share roughly the same vertical line band
        if abs(box[1] - last_box[1]) <= band_tolerance:
            current_line.append(box)
        else:
            # Sort within line
            current_line.sort(key=lambda b: b[0], reverse=is_rtl)
            lines.append(current_line)
            current_line = [box]

    if current_line:
        current_line.sort(key=lambda b: b[0], reverse=is_rtl)
        lines.append(current_line)

    sorted_boxes: list[tuple[int, int, int, int]] = []
    for line in lines:
        sorted_boxes.extend(line)

    return sorted_boxes


# ---------------------------------------------------------------------------
# Recognition Pipeline
# ---------------------------------------------------------------------------


def run_trocr(
    image: np.ndarray,
    *,
    lang: str = "auto",
    model_name: str | None = None,
    batch_size: int = TROCR_BATCH_SIZE,
    request_id: str = "-",
) -> list[ContentItem]:
    """
    Run TrOCR on an image and return structured ContentItems.

    Segments the image into text lines, runs batched Vision-Transformer
    inference, computes sequence confidence scores, and classifies
    each line into label / value.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8, BGR or grayscale).
    lang : str
        Target language / script ("auto", "fr", "ar", "en").
    model_name : str, optional
        Explicit HF model checkpoint.
    batch_size : int
        Batch size for inference.
    request_id : str
        Tracing ID.

    Returns
    -------
    list[ContentItem]
        Extracted content blocks with source="ocr_trocr".
    """
    t_start = time.perf_counter()

    resolved_model = resolve_trocr_model(lang=lang, model_name=model_name)
    is_arabic_model = (
        resolved_model == TROCR_ARABIC_MODEL_NAME or (lang or "").lower() in ("ar", "arabic")
    )

    processor, model, device = get_trocr_bundle(model_name=resolved_model)

    boxes = segment_lines(image, is_rtl=is_arabic_model)
    img_h, img_w = image.shape[:2]

    # Recognition input: even lighting, white paper, dark ink (like IAM training data)
    flat_gray = _flatten_background(_to_gray(image))
    pil_full_image = Image.fromarray(cv2.cvtColor(flat_gray, cv2.COLOR_GRAY2RGB))

    # Prepare line crops; padding is relative to the line height
    crops: list[Image.Image] = []
    crop_bboxes: list[tuple[float, float, float, float]] = []

    for x, y, w, h in boxes:
        pad_x = max(8, int(0.35 * h))
        pad_y = max(4, int(0.2 * h))
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(img_w, x + w + pad_x)
        y1 = min(img_h, y + h + pad_y)

        crop = pil_full_image.crop((x0, y0, x1, y1))
        crops.append(crop)
        crop_bboxes.append((float(x0), float(y0), float(x1), float(y1)))

    items: list[ContentItem] = []

    # Process in batches
    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i : i + batch_size]
        batch_boxes = crop_bboxes[i : i + batch_size]

        pixel_values = processor(
            images=batch_crops, return_tensors="pt"
        ).pixel_values.to(device)

        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=TROCR_MAX_TOKENS,
            )

            # Compute token-level transition scores to obtain real confidence
            transition_scores = model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )

        # Decode generated text
        texts = processor.batch_decode(outputs.sequences, skip_special_tokens=True)

        for text, scores, bbox in zip(texts, transition_scores, batch_boxes):
            clean_text = text.strip()
            if not clean_text:
                continue

            # If Arabic, ensure proper Bidi logical character ordering
            if is_arabic_model and any("\u0600" <= c <= "\u06ff" for c in clean_text):
                clean_text = reconstruct_line_text(clean_text)

            # Average probability across generated tokens
            if len(scores) > 0:
                probs = torch.exp(scores)
                valid_probs = probs[torch.isfinite(probs)]
                if len(valid_probs) > 0:
                    conf = float(valid_probs.mean().item())
                else:
                    conf = 0.5
            else:
                conf = 0.5

            conf = max(0.0, min(1.0, conf))

            if conf < TROCR_MIN_CONFIDENCE:
                continue

            items.extend(
                classify_block(
                    clean_text,
                    bbox=bbox,
                    page=0,
                    confidence=round(conf, 4),
                    source=SOURCE_TROCR,
                )
            )

    # Heuristic table / tabular block grouping
    items = _merge_tabular_blocks(items)

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    logger.info(
        "TrOCR complete: %d blocks from %d lines (model=%s), %.1f ms",
        len(items),
        len(boxes),
        resolved_model,
        elapsed_ms,
        extra={"request_id": request_id},
    )

    return items


# ---------------------------------------------------------------------------
# Public Extractor API
# ---------------------------------------------------------------------------


def extract_trocr(
    image: np.ndarray,
    filename: str = "unknown",
    *,
    lang: str = "auto",
    model_name: str | None = None,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Run TrOCR on an image and return an ExtractionResult.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed image (uint8, BGR or grayscale).
    filename : str
        Source filename for logging.
    lang : str
        Language code ("auto", "fr", "ar", etc.).
    model_name : str, optional
        HF model checkpoint.
    request_id : str
        Tracing ID.

    Returns
    -------
    ExtractionResult
        Result containing the transcribed handwritten content.
    """
    items = run_trocr(
        image,
        lang=lang,
        model_name=model_name,
        request_id=request_id,
    )

    if not items:
        logger.warning(
            "TrOCR found no text in image",
            extra={
                "request_id": request_id,
                "error_code": ErrorCode.TEXT_NOT_FOUND,
            },
        )
        raise ValueError(
            f"[{ErrorCode.TEXT_NOT_FOUND}] "
            "TrOCR found no readable handwritten text in the document."
        )

    return ExtractionResult(
        pages_count=1,
        extraction_method=EXTRACTION_METHOD_TROCR,
        content=items,
    )
