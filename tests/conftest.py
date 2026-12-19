"""Shared test fixtures."""
import pytest

from config.settings import settings
from src.profile import get_profile


@pytest.fixture
def en_profile(monkeypatch):
    """Run a test with the English template profile."""
    monkeypatch.setattr(settings, "profile", "en_generic")
    get_profile.cache_clear()
    yield get_profile()
    get_profile.cache_clear()
