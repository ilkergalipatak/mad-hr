"""Shared helpers."""
from __future__ import annotations

import sys


def setup_console() -> None:
    """Switch stdout/stderr to UTF-8 so non-ASCII text prints on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
