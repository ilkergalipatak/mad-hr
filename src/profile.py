"""Language and domain profiles.

All language- or domain-specific resources live outside the code, in
`profiles/<name>/`:

    profiles/<name>/
        profile.json          labels and user-facing texts
        prompts/*.txt         LLM prompts
        lexicon/<ns>.json     patterns and word lists, one file per module

The active profile is selected with the `PROFILE` setting. Adapting MAD-HR to
another language, legal domain or dataset means writing a new profile; the
code does not change.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from config.settings import settings


class Profile:
    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise FileNotFoundError(f"Profile directory not found: {root}")
        self.root = root
        meta_path = root / "profile.json"
        self.meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )

    @property
    def name(self) -> str:
        return self.root.name

    @lru_cache(maxsize=None)
    def prompt(self, name: str) -> str:
        return (self.root / "prompts" / f"{name}.txt").read_text(encoding="utf-8")

    @lru_cache(maxsize=None)
    def lexicon(self, namespace: str) -> dict[str, Any]:
        """Patterns and word lists of one module (empty dict if not provided)."""
        path = self.root / "lexicon" / f"{namespace}.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def text(self, key: str, **fmt: Any) -> str:
        """User-facing text from profile.json -> "texts"."""
        value = self.meta.get("texts", {}).get(key)
        if value is None:
            raise KeyError(f"Text '{key}' is not defined in profile '{self.name}'")
        return value.format(**fmt) if fmt else value

    def label(self, key: str) -> str:
        """Display label from profile.json -> "labels" (falls back to the key)."""
        return self.meta.get("labels", {}).get(key, key)


@lru_cache(maxsize=None)
def get_profile() -> Profile:
    return Profile(settings.profiles_dir / settings.profile)
