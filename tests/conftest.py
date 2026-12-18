from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"


@pytest.fixture
def raw_dir() -> Path:
    """The repo's data/raw directory; skips the test when it is missing."""
    if not RAW_DIR.is_dir():
        pytest.skip(f"{RAW_DIR} not found")
    return RAW_DIR


@pytest.fixture
def require_raw() -> Callable[..., tuple[Path, ...]]:
    """Factory: resolve files under data/raw, skipping unless all exist."""

    def _require(*relative_paths: str) -> tuple[Path, ...]:
        paths = tuple(RAW_DIR / p for p in relative_paths)
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            pytest.skip(f"missing raw files: {', '.join(missing)}")
        return paths

    return _require
