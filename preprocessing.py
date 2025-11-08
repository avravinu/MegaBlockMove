"""preprocessing.py

Image preparation utilities used prior to OCR:
- Robust image reading for Windows paths
- Local contrast enhancement (CLAHE) to sharpen code glyphs
- Adaptive binarization resilient to dark/light themes
- Light denoising to remove specks without erasing punctuation
- Optional deskew using Hough line orientation
- Resolution upscaling to improve recognition confidence

Design notes:
- Functions are intentionally small and composable to make the pipeline easy
  to test and to swap pieces in/out as needed. We favor clarity over micro-opts.
"""

from pathlib import Path
import cv2
import numpy as np


def imread_any(path: Path):
    """Read images via cv2 with Windows-friendly path handling.

    Using cv2.imdecode with a raw byte buffer avoids issues with non-ASCII
    characters in file paths on Windows.
    """
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def increase_contrast(img_gray):
    """Boost local contrast with CLAHE to enhance code character edges."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)


def binarize(img_gray):
    """Adaptive thresholding robust to varied backgrounds and UI themes."""
    return cv2.adaptiveThreshold(
        img_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )


def denoise(img_bin):
    """Light morphological opening to remove single-pixel specks/noise."""
    kernel = np.ones((1, 1), np.uint8)
    return cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel)


def upscale(img, scale=2.0):
    """Cubic upscaling to a higher effective DPI (~300 dpi target).

    OCR models generally benefit from larger, clearer glyphs up to a point.
    """
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def deskew_if_needed(img_bin):
    """Estimate and correct small skew using Hough line orientation.

    We search for near-horizontal lines and take the median angle; this tends to
    stabilize on code blocks with consistent text baselines.
    """
    edges = cv2.Canny(img_bin, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=120)
    if lines is None:
        return img_bin
    angles = []
    for rho_theta in lines[:100]:
        rho, theta = rho_theta[0]
        angle_deg = (theta * 180 / np.pi) - 90
        if -15 <= angle_deg <= 15:
            angles.append(angle_deg)
    if not angles:
        return img_bin
    angle = float(np.median(angles))
    h, w = img_bin.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        img_bin,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

