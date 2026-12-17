"""Test-session configuration for the Playwright browser cache."""

from __future__ import annotations

import os
from pathlib import Path


def _has_chromium(directory: Path) -> bool:
    try:
        return any(
            child.is_dir() and child.name.startswith("chromium-")
            for child in directory.iterdir()
        )
    except OSError:
        return False


_project_cache = Path(__file__).resolve().parents[1] / ".playwright"
if _has_chromium(_project_cache):
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(_project_cache)
