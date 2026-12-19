"""Ortak yardimcilar."""
from __future__ import annotations

import sys


def setup_console() -> None:
    """Windows konsolunda Turkce karakterler icin stdout/stderr'i UTF-8'e gecir.

    cp1252 varsayilan kodlama 'İ', 'ğ' gibi karakterlerde UnicodeEncodeError verir.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

