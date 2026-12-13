"""List active Gemini models for GEMINI_API_KEY in .env without exposing secrets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CODE_ROOT = str(Path(__file__).resolve().parent.parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from config import REPO_ROOT  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from google import genai  # noqa: E402


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set in .env")
    client = genai.Client(api_key=api_key)
    for model in client.models.list():
        name = getattr(model, "name", "")
        actions = getattr(model, "supported_actions", []) or []
        if "gemini" in name.lower():
            print(f"{name} | actions={actions}")


if __name__ == "__main__":
    main()
