#!/usr/bin/env python3
"""
Module entrypoint wrapper. Delegates to CLI in cli.py to support both CLI and GUI.

Why keep this file?
- Backward compatibility for users running `python imageToCode.py`
- Encourages `python -m imageToCode` when treated as a package
"""

from cli import main


if __name__ == "__main__":
    main()
