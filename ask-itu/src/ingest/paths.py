"""Default locations used by the ingestion commands."""

from __future__ import annotations

from pathlib import Path

from one_itu_common.config import get_settings

MANIFEST_NAME = "corpus_manifest.yaml"


def default_manifest_path() -> Path:
    """The manifest in the checkout; in the current folder when the package is installed elsewhere."""
    checkout = Path(__file__).resolve().parents[2]
    root = checkout if (checkout / MANIFEST_NAME).is_file() else Path.cwd()
    return root / MANIFEST_NAME


def default_corpus_path() -> Path:
    """Where the gateway reads the corpus from (ONE_ITU_CORPUS_DB, default data/corpus.db)."""
    return get_settings().corpus_db


def default_pdf_dir() -> Path:
    """`data/pdfs`, next to the corpus database; holds rr/ and recs/ and is git-ignored."""
    return default_corpus_path().parent / "pdfs"
