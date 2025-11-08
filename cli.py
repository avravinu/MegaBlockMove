"""cli.py

Command-line interface and mode orchestration.

Behaviors:
- If --gui or no --input/--out are provided, launch the Tkinter GUI
- Otherwise, run batch OCR over a file or directory

Why a separate module?
- Keeps argument parsing and I/O concerns separate from OCR logic and GUI code,
  improving testability and reducing coupling.

 Usage
 -----
 GUI mode:
   python -m imageToCode --gui

 CLI mode:
   python -m imageToCode --input path/to/img_or_dir --out out_dir --deskew --lang en
"""
import argparse
import sys
from pathlib import Path

from ocr_engine import init_ocr, process_one


def collect_images(input_path: Path):
    """Return a list of image paths from a file or recurse a directory.

    Parameters
    ----------
    input_path : Path
        Path to an image file or a directory to search recursively.

    Returns
    -------
    list[Path]
        Ordered list of image files to process.
    """
    if input_path.is_file():
        return [input_path]
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    return [p for p in input_path.rglob("*") if p.suffix.lower() in exts]


def main(argv=None):
    """CLI entrypoint. Parses args, dispatches to GUI or batch OCR.

    Parameters
    ----------
    argv : list[str] | None
        Optional argument vector for programmatic invocation. Defaults to
        `None`, using `sys.argv`.

    Behavior
    --------
    - Launches GUI if `--gui` is provided, or if neither `--input` nor `--out`
      are supplied (convenient double-click behavior).
    - Otherwise, validates inputs, initializes a single OCR engine, and
      processes all images found under the input path.

    Exit codes
    ----------
    0 on success; nonzero on error (1: invalid input path, 2: no images or
    missing required args in CLI mode).
    """
    parser = argparse.ArgumentParser(description="Extract code text from screenshots using OCR.")
    parser.add_argument("--input", type=str, help="Image file or directory")
    parser.add_argument("--out", type=str, help="Output directory for .txt files")
    parser.add_argument("--lang", default="en", type=str, help="PaddleOCR language (e.g., en)")
    parser.add_argument("--deskew", action="store_true", help="Try to deskew images")
    parser.add_argument("--suffix", default="_ocr", type=str, help="Suffix for output files (before .txt)")
    parser.add_argument("--gui", action="store_true", help="Launch GUI to select images and convert")
    args = parser.parse_args(argv)

    if args.gui or (not args.input and not args.out):
        from gui_app import launch_gui

        return launch_gui(default_lang=args.lang)

    if not args.input or not args.out:
        print("--input and --out are required in CLI mode", file=sys.stderr)
        sys.exit(2)

    inp = Path(args.input)
    outdir = Path(args.out)
    if not inp.exists():
        print(f"Input path not found: {inp}", file=sys.stderr)
        sys.exit(1)

    images = collect_images(inp)
    if not images:
        print("No images found to process.", file=sys.stderr)
        sys.exit(2)

    print(f"Found {len(images)} image(s). Initializing OCR and processing...")
    ocr = init_ocr(args.lang)
    for p in images:
        try:
            outp = process_one(p, outdir, args, ocr)
            print(f"[OK] {p} -> {outp}")
        except Exception as e:
            print(f"[ERR] {p}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()

