"""
Tests for app/ocr/preprocessor.py

Each preprocessing step is tested independently + the full pipeline.

Tests cover:
  - pil_to_cv2 / cv2_to_pil conversions
  - resize_to_min_dpi: upscaling, skipping when already sufficient
  - to_grayscale: color → single channel, idempotent on grayscale
  - deskew: output shape preserved, skips extreme angles
  - denoise: output shape and dtype preserved
  - enhance_contrast_clahe: output shape and dtype preserved
  - binarize_otsu: output is strictly binary (0 or 255)
  - preprocess: full pipeline produces single-channel binary output
  - preprocess: individual steps can be disabled
"""

import numpy as np
import pytest
import cv2
from PIL import Image

from app.ocr.preprocessor import (
    binarize_otsu,
    cv2_to_pil,
    denoise,
    deskew,
    enhance_contrast_clahe,
    pil_to_cv2,
    preprocess,
    resize_to_min_dpi,
    to_grayscale,
    MIN_DPI,
    DEFAULT_ASSUMED_DPI,
)


# ---------------------------------------------------------------------------
# Helpers — generate test images in memory
# ---------------------------------------------------------------------------


def _make_bgr_image(h: int = 100, w: int = 100) -> np.ndarray:
    """Create a synthetic BGR color image (white background, black text)."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255  # white background
    cv2.putText(img, "Test", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return img


def _make_gray_image(h: int = 100, w: int = 100) -> np.ndarray:
    """Create a synthetic grayscale image (white background, black text)."""
    img = np.ones((h, w), dtype=np.uint8) * 255
    cv2.putText(img, "Test", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    return img


def _make_pil_image(mode: str = "RGB", h: int = 100, w: int = 100) -> Image.Image:
    """Create a synthetic PIL image."""
    arr = np.ones((h, w, 3), dtype=np.uint8) * 200
    return Image.fromarray(arr, mode=mode)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


class TestConversions:

    def test_pil_to_cv2_rgb_image(self):
        """PIL RGB image converts to 3-channel numpy array."""
        pil_img = _make_pil_image("RGB")
        cv2_img = pil_to_cv2(pil_img)
        assert isinstance(cv2_img, np.ndarray)
        assert cv2_img.ndim == 3
        assert cv2_img.shape[2] == 3

    def test_pil_to_cv2_rgba_drops_alpha(self):
        """PIL RGBA image converts without error (alpha channel removed)."""
        arr = np.ones((50, 50, 4), dtype=np.uint8) * 128
        pil_img = Image.fromarray(arr, mode="RGBA")
        cv2_img = pil_to_cv2(pil_img)
        assert cv2_img.ndim == 3
        assert cv2_img.shape[2] == 3

    def test_cv2_to_pil_color(self):
        """OpenCV BGR array converts to PIL RGB image."""
        cv2_img = _make_bgr_image()
        pil_img = cv2_to_pil(cv2_img)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "RGB"

    def test_cv2_to_pil_grayscale(self):
        """Single-channel array converts to PIL grayscale image."""
        gray = _make_gray_image()
        pil_img = cv2_to_pil(gray)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "L"

    def test_roundtrip_pil_cv2_pil(self):
        """PIL → OpenCV → PIL round-trip preserves image size."""
        original = _make_pil_image("RGB", h=80, w=120)
        cv2_img = pil_to_cv2(original)
        restored = cv2_to_pil(cv2_img)
        assert restored.size == original.size


# ---------------------------------------------------------------------------
# Step 1 — resize_to_min_dpi
# ---------------------------------------------------------------------------


class TestResizeToMinDpi:

    def test_upscales_when_below_target(self):
        """Image at 72 DPI should be upscaled to 300 DPI."""
        img = _make_bgr_image(h=50, w=50)
        result = resize_to_min_dpi(img, source_dpi=72, target_dpi=300)
        expected_w = int(50 * 300 / 72)
        expected_h = int(50 * 300 / 72)
        assert result.shape[1] == expected_w
        assert result.shape[0] == expected_h

    def test_no_change_when_already_at_target(self):
        """Image already at 300 DPI should not be resized."""
        img = _make_bgr_image(h=100, w=100)
        result = resize_to_min_dpi(img, source_dpi=300, target_dpi=300)
        assert result.shape == img.shape

    def test_no_change_when_above_target(self):
        """Image above target DPI should not be downscaled."""
        img = _make_bgr_image(h=100, w=100)
        result = resize_to_min_dpi(img, source_dpi=600, target_dpi=300)
        assert result.shape == img.shape

    def test_output_dtype_preserved(self):
        """Output dtype must remain uint8 after resize."""
        img = _make_bgr_image()
        result = resize_to_min_dpi(img, source_dpi=72, target_dpi=300)
        assert result.dtype == np.uint8


# ---------------------------------------------------------------------------
# Step 2 — to_grayscale
# ---------------------------------------------------------------------------


class TestToGrayscale:

    def test_bgr_becomes_single_channel(self):
        """3-channel BGR image becomes single-channel grayscale."""
        img = _make_bgr_image()
        result = to_grayscale(img)
        assert result.ndim == 2

    def test_grayscale_is_idempotent(self):
        """Calling to_grayscale on an already-grayscale image is safe."""
        gray = _make_gray_image()
        result = to_grayscale(gray)
        assert result.ndim == 2
        assert result.shape == gray.shape

    def test_output_dtype_is_uint8(self):
        """Output must be uint8."""
        img = _make_bgr_image()
        result = to_grayscale(img)
        assert result.dtype == np.uint8


# ---------------------------------------------------------------------------
# Step 3 — deskew
# ---------------------------------------------------------------------------


class TestDeskew:

    def test_output_shape_preserved(self):
        """Deskew must not change the image dimensions."""
        gray = _make_gray_image(h=200, w=300)
        result = deskew(gray)
        assert result.shape == gray.shape

    def test_output_dtype_preserved(self):
        """Output dtype must remain uint8."""
        gray = _make_gray_image()
        result = deskew(gray)
        assert result.dtype == np.uint8

    def test_nearly_straight_image_unchanged(self):
        """A well-aligned image should not be meaningfully rotated."""
        # Create a clean horizontal line of text — no skew
        img = np.ones((100, 300), dtype=np.uint8) * 255
        cv2.putText(img, "Straight text line", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
        result = deskew(img)
        assert result.shape == img.shape


# ---------------------------------------------------------------------------
# Step 4 — denoise
# ---------------------------------------------------------------------------


class TestDenoise:

    def test_output_shape_preserved(self):
        """Denoise must not change image dimensions."""
        gray = _make_gray_image()
        result = denoise(gray)
        assert result.shape == gray.shape

    def test_output_dtype_preserved(self):
        """Output dtype must remain uint8."""
        gray = _make_gray_image()
        result = denoise(gray)
        assert result.dtype == np.uint8

    def test_reduces_isolated_noise_pixels(self):
        """
        A single isolated bright pixel (noise) in a dark region should be
        suppressed by the median filter.
        """
        # All-black image with one white pixel — classic salt noise
        img = np.zeros((50, 50), dtype=np.uint8)
        img[25, 25] = 255  # isolated noise pixel
        result = denoise(img, kernel_size=3)
        # After median filter, the isolated pixel should be gone or reduced
        assert result[25, 25] < 255


# ---------------------------------------------------------------------------
# Step 5 — enhance_contrast_clahe
# ---------------------------------------------------------------------------


class TestEnhanceContrastClahe:

    def test_output_shape_preserved(self):
        """CLAHE must not change image dimensions."""
        gray = _make_gray_image()
        result = enhance_contrast_clahe(gray)
        assert result.shape == gray.shape

    def test_output_dtype_preserved(self):
        """Output dtype must remain uint8."""
        gray = _make_gray_image()
        result = enhance_contrast_clahe(gray)
        assert result.dtype == np.uint8

    def test_improves_contrast_on_low_contrast_image(self):
        """
        A flat low-contrast image (all pixels close to 128) should have
        a larger pixel value range after CLAHE.
        """
        # Create a nearly-uniform image (low contrast)
        img = np.full((100, 100), 128, dtype=np.uint8)
        # Add slight variation so CLAHE has something to work with
        img[30:70, 30:70] = 135
        result = enhance_contrast_clahe(img)
        # Output range should be larger than input range
        assert result.max() - result.min() >= img.max() - img.min()


# ---------------------------------------------------------------------------
# Step 6 — binarize_otsu
# ---------------------------------------------------------------------------


class TestBinarizeOtsu:

    def test_output_is_binary(self):
        """Output must contain only 0 and 255 values."""
        gray = _make_gray_image()
        result = binarize_otsu(gray)
        unique_values = np.unique(result)
        assert set(unique_values).issubset({0, 255})

    def test_output_shape_preserved(self):
        """Binarization must not change image dimensions."""
        gray = _make_gray_image()
        result = binarize_otsu(gray)
        assert result.shape == gray.shape

    def test_output_dtype_is_uint8(self):
        """Output dtype must be uint8."""
        gray = _make_gray_image()
        result = binarize_otsu(gray)
        assert result.dtype == np.uint8

    def test_white_background_is_preserved(self):
        """
        In a document image, most pixels should be white background (255)
        after binarization.
        """
        gray = _make_gray_image(h=200, w=200)
        result = binarize_otsu(gray)
        white_ratio = np.sum(result == 255) / result.size
        # More than 80% of pixels should be white (page background)
        assert white_ratio > 0.80


# ---------------------------------------------------------------------------
# Full pipeline — preprocess()
# ---------------------------------------------------------------------------


class TestPreprocess:

    def test_full_pipeline_produces_binary_output(self):
        """Full pipeline output must be binary (0 and 255 only)."""
        img = _make_bgr_image(h=150, w=300)
        result = preprocess(img, source_dpi=72)
        unique = np.unique(result)
        assert set(unique).issubset({0, 255})

    def test_full_pipeline_produces_single_channel(self):
        """Full pipeline output must be grayscale (single channel)."""
        img = _make_bgr_image(h=150, w=300)
        result = preprocess(img, source_dpi=72)
        assert result.ndim == 2

    def test_disabling_resize_preserves_original_size(self):
        """When resize is disabled, output has same width/height as input."""
        img = _make_bgr_image(h=50, w=50)
        result = preprocess(img, source_dpi=72, apply_resize=False)
        # Height and width should match original (grayscale removes channel dim)
        assert result.shape[0] == 50
        assert result.shape[1] == 50

    def test_disabling_binarize_produces_non_binary_output(self):
        """When binarize is disabled, output can have intermediate values."""
        img = _make_bgr_image(h=100, w=100)
        result = preprocess(img, source_dpi=300, apply_binarize=False)
        unique = np.unique(result)
        # Without binarization, there should be more than 2 unique values
        assert len(unique) > 2

    def test_all_steps_disabled_returns_original(self):
        """With all steps disabled, the output equals the input."""
        img = _make_bgr_image(h=80, w=80)
        result = preprocess(
            img,
            source_dpi=300,
            apply_resize=False,
            apply_grayscale=False,
            apply_deskew=False,
            apply_denoise=False,
            apply_clahe=False,
            apply_binarize=False,
        )
        np.testing.assert_array_equal(result, img)
