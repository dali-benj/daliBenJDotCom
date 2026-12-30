"""Shared test setup.

Environment variables are set before any project module is imported, because `mcp_server.app`
builds the server (and opens runtime.db) at import time.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="one-itu-tests-"))
os.environ.setdefault("ONE_ITU_RUNTIME_DB", str(_TMP / "runtime.db"))
os.environ.setdefault("ONE_ITU_AUDIT_SALT", "test-salt")

import pytest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
CORPUS_DB = PROJECT_ROOT / "data" / "corpus.db"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def corpus_db_path() -> Path:
    """Path to the real built corpus. Tests that need it are skipped when it has not been built."""
    if not CORPUS_DB.is_file():
        pytest.skip("data/corpus.db has not been built (run: uv run python -m ingest.ingest)")
    return CORPUS_DB
