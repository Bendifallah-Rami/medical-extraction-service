"""
Image preprocessing pipeline — app/ocr/preprocessor.py

Prepares images (and scanned PDF pages) for OCR by applying a sequence
of image enhancement steps. Each step is an independent, testable, and
individually disableable function.

Pipeline order (validated by research):
    1. resize_to_min_dpi()     — ensure at least 300 DPI for OCR accuracy
    2. to_grayscale()          — convert color → grayscale
    3. deskew()                — correct physical scan angle
    4. denoise()               — remove scanner noise (median / bilateral)
    5. enhance_contrast_clahe()— fix uneven lighting with CLAHE
    6. binarize_otsu()         — produce clean black/white image

Entry point
-----------
Call ``preprocess(image)`` to run the full pipeline, or call any
individual function for targeted processing or testing.

Input / Output types
--------------------
All functions accept and return ``numpy.ndarray`` (OpenCV format, uint8).
Use ``pil_to_cv2()`` and ``cv2_to_pil()`` helpers to convert between
PIL and OpenCV when needed (e.g. when reading from Pillow uploads).

Medical data privacy
--------------------
No image content is ever logged — only metadata (shape, DPI, skew angle,
timing). The ``request_id`` is the only tracing token in logs.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum DPI required by Tesseract for reliable character recognition.
# Below this, characters are too small → recognition errors.
MIN_DPI: int = 300

# Default DPI assumed when the image has no embedded DPI metadata.
DEFAULT_ASSUMED_DPI: int = 72

# Median blur kernel size for denoising (must be odd).
# 3 = light denoise (preserves thin strokes like accents)
MEDIAN_BLUR_KERNEL: int = 3

# CLAHE parameters — Contrast Limited Adaptive Histogram Equalization
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)

# Otsu binarization output: 0 = black, 255 = white
OTSU_MAX_VALUE: int = 255

# Deskew: maximum angle (degrees) to attempt correction.
# Beyond this the document is likely upside-down or rotated 90°, not skewed.
MAX_SKEW_ANGLE: float = 10.0


# ---------------------------------------------------------------------------
# Type conversion helpers
# ---------------------------------------------------------------------------


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL Image to an OpenCV-compatible numpy array.

    PIL stores images in RGB order; OpenCV uses BGR order.
    This function converts the color space accordingly.

    Parameters
    ----------
    image : PIL.Image.Image
        Source PIL image (any mode: RGB, RGBA, L, etc.).

    Returns
    -------
    np.ndarray
        uint8 numpy array in BGR format (or single-channel for grayscale).
    """
    # Convert RGBA → RGB first to avoid issues with alpha channel
    if image.mode == "RGBA":
        image = image.convert("RGB")

    # Convert to numpy array (RGB order from PIL)
    arr = np.array(image, dtype=np.uint8)

    # If grayscale (2D array), no channel conversion needed
    if arr.ndim == 2:
        return arr

    # RGB → BGR for OpenCV
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """
    Convert an OpenCV numpy array back to a PIL Image.

    Parameters
    ----------
    image : np.ndarray
        uint8 numpy array (BGR or single-channel grayscale).

    Returns
    -------
    PIL.Image.Image
        PIL image in RGB or grayscale mode.
    """
    if image.ndim == 2:
        # Grayscale — no channel conversion needed
        return Image.fromarray(image, mode="L")

    # BGR → RGB for PIL
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


# ---------------------------------------------------------------------------
# Step 1 — Resize to minimum DPI
# ---------------------------------------------------------------------------


def resize_to_min_dpi(
    image: np.ndarray,
    source_dpi: int = DEFAULT_ASSUMED_DPI,
    target_dpi: int = MIN_DPI,
) -> np.ndarray:
    """
    Upscale the image so its effective DPI reaches at least ``target_dpi``.

    Tesseract is optimized for 300 DPI. Below this threshold, characters
    are physically too small in the pixel grid for reliable recognition.

    Parameters
    ----------
    image : np.ndarray
        Input image (any number of channels).
    source_dpi : int
        The current DPI of the image. If unknown, use DEFAULT_ASSUMED_DPI.
        Web images and phone photos are typically 72 DPI.
        Scanned documents are often 150 or 200 DPI.
    target_dpi : int
        The desired output DPI. Default is MIN_DPI (300).

    Returns
    -------
    np.ndarray
        Upscaled image if source_dpi < target_dpi, otherwise the original
        image unchanged.

    Notes
    -----
    We use INTER_CUBIC interpolation for upscaling — it produces
    smoother results than INTER_LINEAR and avoids the pixelation of
    INTER_NEAREST, which would break thin strokes on letters.
    """
    # No upscaling needed if already at or above target DPI
    if source_dpi >= target_dpi:
        logger.debug(
            "Resize skipped: source DPI %d >= target %d", source_dpi, target_dpi
        )
        return image

    # Calculate the scale factor
    scale = target_dpi / source_dpi

    original_h, original_w = image.shape[:2]
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    logger.debug(
        "Resize: %dx%d → %dx%d (scale=%.2f, %d→%d DPI)",
        original_w, original_h,
        new_w, new_h,
        scale,
        source_dpi, target_dpi,
    )

    return resized


# ---------------------------------------------------------------------------
# Step 2 — Convert to grayscale
# ---------------------------------------------------------------------------


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a color image to grayscale (single channel).

    OCR engines work on intensity values, not color. Converting to
    grayscale reduces noise from color variations and simplifies all
    subsequent processing steps.

    Parameters
    ----------
    image : np.ndarray
        Input image. May be BGR (3 channels) or already grayscale (1 channel).

    Returns
    -------
    np.ndarray
        Single-channel (grayscale) uint8 image.
    """
    # Already grayscale — 2D array means single channel
    if image.ndim == 2:
        logger.debug("Grayscale skipped: image is already single-channel")
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    logger.debug(
        "Grayscale: %d channels → 1 channel", image.shape[2]
    )

    return gray


# ---------------------------------------------------------------------------
# Step 3 — Deskew (correct scan angle)
# ---------------------------------------------------------------------------


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct the skew angle of a scanned document.

    Scanners often introduce a slight rotation (1–5°). Tesseract's word
    segmentation algorithm assumes horizontal text lines — even a small
    angle significantly degrades recognition accuracy.

    Strategy:
      1. Threshold to binary (Otsu) to isolate foreground
      2. Find all non-zero (dark) pixels
      3. Fit a minimum-area bounding rectangle around them (``cv2.minAreaRect``)
      4. Extract the angle from this rectangle
      5. Rotate the image to compensate

    Parameters
    ----------
    image : np.ndarray
        Grayscale uint8 image (must be single-channel).

    Returns
    -------
    np.ndarray
        Deskewed grayscale image. If the detected angle is beyond
        MAX_SKEW_ANGLE, the original image is returned unchanged
        (likely a different problem than skew, e.g. 90° rotation).

    Notes
    -----
    We use ``BORDER_REPLICATE`` to fill the border created by rotation,
    which avoids black or white strips at the edges that would confuse
    the OCR engine.
    """
    # Threshold to binary to isolate text pixels
    # THRESH_BINARY_INV: dark text on white background → white pixels on black
    _, binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find coordinates of all foreground (text) pixels
    coords = np.column_stack(np.where(binary > 0))

    # Need at least a few pixels to compute angle
    if len(coords) < 10:
        logger.debug("Deskew skipped: too few foreground pixels")
        return image

    # Fit a minimum-area rectangle around all text pixels
    # minAreaRect returns ((cx, cy), (w, h), angle)
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]  # angle in degrees, range [-90, 0)

    # Convert OpenCV's angle convention to standard degrees
    # OpenCV returns angle in [-90, 0); we want rotation in (-45, 45]
    if angle < -45:
        angle = 90 + angle

    # Guard: ignore extreme angles — likely not a skew issue
    if abs(angle) > MAX_SKEW_ANGLE:
        logger.debug(
            "Deskew skipped: detected angle %.2f° exceeds MAX_SKEW_ANGLE (%.1f°)",
            angle, MAX_SKEW_ANGLE,
        )
        return image

    # Build the rotation matrix around the image center
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)

    # Apply rotation — fill new border pixels with white (255) to match
    # a white page background
    deskewed = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    logger.debug("Deskew: corrected angle = %.2f°", angle)

    return deskewed


# ---------------------------------------------------------------------------
# Step 4 — Denoise
# ---------------------------------------------------------------------------


def denoise(
    image: np.ndarray,
    kernel_size: int = MEDIAN_BLUR_KERNEL,
) -> np.ndarray:
    """
    Remove scanner noise using a median blur filter.

    Scanners introduce "salt-and-pepper" noise — random black and white
    pixels that OCR may misread as punctuation or diacritics. The median
    filter replaces each pixel with the **median** of its neighbors,
    which eliminates isolated noise pixels while preserving text edges
    better than a mean (averaging) filter.

    Parameters
    ----------
    image : np.ndarray
        Grayscale uint8 image.
    kernel_size : int
        Size of the neighborhood square (must be odd). Larger = stronger
        denoising, but risks blurring thin strokes. Default 3 is safe
        for most scanned documents.

    Returns
    -------
    np.ndarray
        Denoised grayscale image.
    """
    denoised = cv2.medianBlur(image, kernel_size)

    logger.debug("Denoise: median blur, kernel=%d", kernel_size)

    return denoised


# ---------------------------------------------------------------------------
# Step 5 — Contrast enhancement (CLAHE)
# ---------------------------------------------------------------------------


def enhance_contrast_clahe(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
) -> np.ndarray:
    """
    Enhance local contrast using CLAHE (Contrast Limited Adaptive
    Histogram Equalization).

    Problem: scanned documents often have uneven lighting — one corner
    is darker than another. Standard histogram equalization fixes the
    global contrast but can over-amplify noise.

    CLAHE works on small tiles of the image independently, then stitches
    them together. This handles local lighting variations while the
    ``clip_limit`` prevents noise amplification.

    Parameters
    ----------
    image : np.ndarray
        Grayscale uint8 image.
    clip_limit : float
        Maximum contrast amplification per tile. Higher = more contrast
        but more noise. 2.0 is standard for document scanning.
    tile_grid : tuple[int, int]
        Number of tiles in (rows, cols). (8, 8) means the image is
        divided into 64 tiles.

    Returns
    -------
    np.ndarray
        Contrast-enhanced grayscale image.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    enhanced = clahe.apply(image)

    logger.debug(
        "CLAHE: clip_limit=%.1f, tile_grid=%s", clip_limit, tile_grid
    )

    return enhanced


# ---------------------------------------------------------------------------
# Step 6 — Binarization (Otsu's method)
# ---------------------------------------------------------------------------


def binarize_otsu(image: np.ndarray) -> np.ndarray:
    """
    Convert the grayscale image to pure black and white using Otsu's method.

    Otsu's algorithm automatically finds the optimal threshold value that
    separates foreground (text) from background (page). It analyzes the
    pixel intensity histogram and picks the threshold that minimizes
    within-class variance.

    Why this matters for OCR: most OCR engines are optimized for binary
    (black/white) input. Feeding grayscale images introduces ambiguity
    at letter edges, leading to recognition errors.

    Parameters
    ----------
    image : np.ndarray
        Grayscale uint8 image (single-channel).

    Returns
    -------
    np.ndarray
        Binary image: pixels are either 0 (black/text) or 255 (white/background).
    """
    # cv2.THRESH_BINARY: dark text → 0 (black), background → 255 (white)
    # cv2.THRESH_OTSU: automatically compute optimal threshold
    # Passing threshold=0 means "let Otsu decide the threshold value"
    _, binary = cv2.threshold(
        image, 0, OTSU_MAX_VALUE, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    logger.debug("Binarize: Otsu thresholding applied")

    return binary


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def preprocess(
    image: np.ndarray,
    source_dpi: int = DEFAULT_ASSUMED_DPI,
    *,
    apply_resize: bool = True,
    apply_grayscale: bool = True,
    apply_deskew: bool = True,
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    apply_binarize: bool = True,
    request_id: str = "-",
) -> np.ndarray:
    """
    Run the full image preprocessing pipeline.

    Each step can be individually disabled via its ``apply_*`` flag.
    This allows fine-tuning for specific document types without
    modifying the pipeline structure.

    Pipeline order
    --------------
    resize → grayscale → deskew → denoise → CLAHE → binarize

    Parameters
    ----------
    image : np.ndarray
        Raw input image in BGR (OpenCV) format.
    source_dpi : int
        DPI of the input image (if known). Defaults to 72 (web/phone).
    apply_resize : bool
        Whether to upscale to MIN_DPI. Default True.
    apply_grayscale : bool
        Whether to convert to grayscale. Default True.
    apply_deskew : bool
        Whether to correct skew angle. Default True.
    apply_denoise : bool
        Whether to apply median blur denoising. Default True.
    apply_clahe : bool
        Whether to apply CLAHE contrast enhancement. Default True.
    apply_binarize : bool
        Whether to apply Otsu binarization. Default True.
    request_id : str
        Tracing ID for structured logs.

    Returns
    -------
    np.ndarray
        Preprocessed image ready for OCR input.
    """
    logger.info(
        "Preprocessing started: shape=%s, dpi=%d",
        image.shape,
        source_dpi,
        extra={"request_id": request_id},
    )

    result = image

    if apply_resize:
        result = resize_to_min_dpi(result, source_dpi=source_dpi)

    if apply_grayscale:
        result = to_grayscale(result)

    if apply_deskew:
        result = deskew(result)

    if apply_denoise:
        result = denoise(result)

    if apply_clahe:
        result = enhance_contrast_clahe(result)

    if apply_binarize:
        result = binarize_otsu(result)

    logger.info(
        "Preprocessing complete: output shape=%s",
        result.shape,
        extra={"request_id": request_id},
    )

    return result


# Longest image side (px) fed to the handwriting pipeline. Larger photos are
# downscaled: TrOCR resizes every line crop to 384x384, so extra pixels only
# cost time, and upscaling low-DPI photos (as printed OCR does) just blurs ink.
HTR_MAX_SIDE: int = 2400

# Maximum skew (degrees) corrected for handwriting.
HTR_MAX_SKEW: float = 8.0


def _estimate_skew_projection(gray: np.ndarray) -> float:
    """
    Estimate page skew by maximising the variance of the horizontal ink
    projection (text lines are sharpest when the page is level).

    Unlike ``deskew()`` this ignores table borders and photo backgrounds,
    which fool the minAreaRect approach.
    """
    h, w = gray.shape[:2]
    scale = 700.0 / max(h, w) if max(h, w) > 700 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray

    k = max(15, int(0.03 * max(small.shape[:2]))) | 1
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    diff = cv2.subtract(bg, small)
    if int(diff.max()) < 20:
        return 0.0
    _, ink = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    sh, sw = ink.shape[:2]
    center = (sw / 2.0, sh / 2.0)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-HTR_MAX_SKEW, HTR_MAX_SKEW + 0.01, 0.5):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(ink, m, (sw, sh), flags=cv2.INTER_NEAREST)
        score = float(np.var((rotated > 0).sum(axis=1)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def deskew_htr(image: np.ndarray) -> np.ndarray:
    """Level a handwritten page; no-op for angles under 0.5 degrees."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = _estimate_skew_projection(gray)
    if abs(angle) < 0.5:
        return image

    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    logger.debug("HTR deskew: corrected angle = %.2f°", angle)
    return cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_htr(
    image: np.ndarray,
    source_dpi: int = DEFAULT_ASSUMED_DPI,
    *,
    request_id: str = "-",
) -> np.ndarray:
    """
    Run an image preprocessing pipeline optimized for Handwritten Text Recognition (HTR).

    Unlike traditional OCR engines that perform best on harsh 1-bit binary images,
    Vision Transformer models (like TrOCR) achieve significantly higher accuracy
    when subtle ink pressure gradients, anti-aliased edges, and stroke textures
    are preserved.

    Therefore, this pipeline:
      - Downscales oversized photos to ``HTR_MAX_SIDE`` (never upscales: that only
        blurs strokes and makes line segmentation slower)
      - Converts to grayscale
      - Corrects page skew from the ink line structure (robust to photo backgrounds)
      - Lightly denoises scanner dust
      - Intentionally SKIPS global Otsu binarization and CLAHE: lighting is
        normalised later, per page and per line, by the HTR segmenter

    ``source_dpi`` is accepted for API compatibility with ``preprocess``.
    """
    result = image
    h, w = result.shape[:2]
    longest = max(h, w)
    if longest > HTR_MAX_SIDE:
        s = HTR_MAX_SIDE / longest
        result = cv2.resize(
            result, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
        )

    result = to_grayscale(result)
    result = deskew_htr(result)
    result = denoise(result)

    logger.info(
        "HTR preprocessing complete: output shape=%s",
        result.shape,
        extra={"request_id": request_id},
    )
    return result
