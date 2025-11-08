"""ocr_engine.py

PaddleOCR integration and text grouping utilities.

Responsibilities:
- Initialize PaddleOCR with angle classification (handles rotated snippets)
- Run OCR on preprocessed images
- Convert detection boxes into left-to-right text lines for code readability

Rationale:
- OCR returns fragments in reading order per box; grouping by approximate
  baseline (Y) and sorting by X reconstructs lines similar to source code.

Key design decisions:
- We keep PaddleOCR initialization outside the hot loop to avoid model reloads.
- Angle classification is enabled to handle slight rotations commonly seen in
  screenshots; we still offer a classical deskew in preprocessing for larger
  skews.
- Line grouping uses a tolerant Y-threshold to cope with imperfect box geometry
  while preserving left-to-right order within a line.
"""
from pathlib import Path
import cv2
from paddleocr import PaddleOCR
import os
import paddle

from preprocessing import (
    imread_any,
    increase_contrast,
    binarize,
    denoise,
    upscale,
    deskew_if_needed,
)


def init_ocr(lang: str) -> PaddleOCR:
    """Create and return a configured PaddleOCR instance.

    Parameters
    ----------
    lang : str
        Language code for PaddleOCR models. For English, both "en" and
        "eng" map to the same model; we normalize to "en".

    Returns
    -------
    PaddleOCR
        A ready-to-use OCR engine with angle classification enabled.

    Notes
    -----
    - If a GPU-enabled PaddlePaddle is installed and CUDA is available,
      PaddleOCR will automatically leverage the GPU.
    - `show_log=False` keeps console output clean in batch/GUI modes.
    """
    mapped = "en" if lang.lower().startswith("en") else lang
    try:
        return PaddleOCR(use_angle_cls=True, lang=mapped)
    except Exception:
        # Fallback: force CPU if GPU init or backend optimization flags mismatch
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            paddle.set_device("cpu")
        except Exception:
            pass
        return PaddleOCR(use_angle_cls=True, lang=mapped)


def group_results_into_lines(results, y_threshold: int = 10):
    """Aggregate OCR boxes into textual lines in reading order.

    Parameters
    ----------
    results : list
        PaddleOCR detection list for a single image. Each item is a tuple
        of (box_points, (text, confidence)).
    y_threshold : int, optional
        Maximum vertical distance (in pixels) for two fragments to be
        considered part of the same line. Defaults to 10, which works well
        for typical code font sizes after our upscaling.

    Returns
    -------
    list[str]
        Lines of text reconstructed by grouping fragments that share a
        similar baseline and sorting them left-to-right.

    Implementation details
    ----------------------
    - We compute a fragment's representative Y as the minimum Y of its box
      (approximate top). Median/baseline estimators are possible, but the
      top edge is robust for code with consistent baselines.
    - We join fragments with a single space. This favors readability; if
      exact spacing matters (e.g., alignment), consider a more advanced
      merging strategy using box gaps to insert spaces or tabs.
    """
    items = []
    for box, (text, conf) in results:
        if not text:
            continue
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        top = int(min(ys))
        left = int(min(xs))
        items.append((top, left, text))
    items.sort(key=lambda t: (t[0], t[1]))
    lines = []
    current_line = []
    current_y = None
    for top, left, text in items:
        if current_y is None or abs(top - current_y) <= y_threshold:
            current_line.append((left, text))
            current_y = top if current_y is None else min(current_y, top)
        else:
            current_line.sort(key=lambda t: t[0])
            lines.append(" ".join(t for _, t in current_line))
            current_line = [(left, text)]
            current_y = top
    if current_line:
        current_line.sort(key=lambda t: t[0])
        lines.append(" ".join(t for _, t in current_line))
    return lines


def process_one(path: Path, out_dir: Path, args, ocr: PaddleOCR):
    """Run the full OCR pipeline for a single image and write a .txt output.

    Steps
    -----
    1) Read image robustly and convert to grayscale.
    2) Enhance local contrast to sharpen glyph edges.
    3) Adaptive binarization to normalize backgrounds/themes.
    4) Optional deskew (classical) to correct larger rotations.
    5) Light denoising to remove specks without harming punctuation.
    6) Upscale to ~300 dpi equivalent for better recognition.
    7) Run PaddleOCR with angle classification.
    8) Group fragments into lines and write to UTF-8 text file.

    Parameters
    ----------
    path : Path
        Input image path.
    out_dir : Path
        Output directory where the .txt will be saved.
    args : Any
        Object with at least attributes: `deskew` (bool) and `suffix` (str).
    ocr : PaddleOCR
        Initialized OCR engine (reused across files for performance).

    Returns
    -------
    Path
        The path to the written .txt file.

    Caveats
    -------
    - We convert grayscale to BGR before OCR because PaddleOCR expects
      3-channel input. This avoids a silent performance drop or failure.
    - If exact indentation needs to be preserved, post-processing based on
      detected box gaps can be added where we currently join with spaces.
    """
    img = imread_any(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = increase_contrast(gray)
    binimg = binarize(gray)
    if getattr(args, "deskew", False):
        binimg = deskew_if_needed(binimg)
    den = denoise(binimg)
    up = upscale(den, scale=max(1.5, 300 / 96))

    if len(up.shape) == 2:
        up_color = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
    else:
        up_color = up
    result = ocr.ocr(up_color, cls=True)
    results = result[0] if result else []
    lines = group_results_into_lines(results)

    out_name = path.stem + args.suffix + ".txt"
    out_path = out_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path

