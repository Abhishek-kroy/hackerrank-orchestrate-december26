"""Main CLI entry point for generating output.csv (`python3 code/main.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from agent.runner import main  # noqa: E402

if __name__ == "__main__":
    main()
