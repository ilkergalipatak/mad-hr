"""Prompt yukleyici — tum system/user promptlari .txt dosyalarinda tutulur."""
from __future__ import annotations

from functools import lru_cache

from config.settings import settings


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = settings.prompts_dir / f"{name}.txt"
    return path.read_text(encoding="utf-8")
