"""Shared test isolation for environment-backed settings."""

from collections.abc import Generator
from pathlib import Path

import pytest

from shared.config import get_settings
from shared.module_paths import install_learning_module_paths

install_learning_module_paths()


@pytest.fixture(autouse=True)
def clear_settings_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[None, None, None]:
    """Keep settings and local dotenv files isolated between tests."""
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
