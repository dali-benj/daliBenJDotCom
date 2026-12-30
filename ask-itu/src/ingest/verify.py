"""Integrity and acceptance checks on a corpus database (SAD VC-03.3 step 3, REQ-DB-003).

The build runs these on `corpus.build.db` before it replaces `corpus.db`; `--check` runs them on
an existing `corpus.db` together with a comparison against the manifest.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from .corpus_store import content_sha256
from .manifest import Manifest

MIN_SUPERSEDED_NORMATIVE_EDGES = 2  # SRS acceptance for REQ-FN-301..305

SUPERSEDED_EDGES_SQL = """
    SELECT e.source_doc_id, e.target_doc_id, e.cited_edition, e.cited_edition_date, e.cited_edition_status,
           e.ref_type, e.source_section, e.source_page, e.excerpt, t.in_force_edition
    FROM citation_edges e
    JOIN standards_nodes s ON s.doc_id = e.source_doc_id
    JOIN standards_nodes t ON t.doc_id = e.target_doc_id
    WHERE s.status = 'In Force' AND e.cited_edition_status IN ('Superseded', 'Withdrawn') AND e.ref_type = ?
    ORDER BY e.id
"""


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def verify_corpus(conn: sqlite3.Connection) -> list[Check]:
    """Checks that need only the database."""
    orphans = conn.execute("PRAGMA foreign_key_check").fetchall()
    integrity = [row[0] for row in conn.execute("PRAGMA integrity_check")]
    superseded = len(conn.execute(SUPERSEDED_EDGES_SQL, ("Normative",)).fetchall())
    footnotes = {row[0] for row in conn.execute("SELECT footnote_id FROM rr_footnotes")}
    referenced = {
        footnote_id
        for (ids,) in conn.execute("SELECT footnote_ids_json FROM rr_allocations")
        for footnote_id in json.loads(ids)
    }
    missing = sorted(referenced - footnotes)
    fts_rows = conn.execute("SELECT count(*) FROM rr_clauses_fts").fetchone()[0]
    allocations = conn.execute("SELECT count(*) FROM rr_allocations").fetchone()[0]
    ingested = conn.execute("SELECT count(*) FROM standards_nodes WHERE ingested = 1").fetchone()[0]
    return [
        Check("foreign_key_check", not orphans, f"{len(orphans)} orphan rows"),
        Check("integrity_check", integrity == ["ok"], "; ".join(integrity[:3])),
        Check(
            "superseded_normative_edges",
            superseded >= MIN_SUPERSEDED_NORMATIVE_EDGES,
            f"{superseded} normative edges from In Force documents cite a Superseded or Withdrawn edition"
            f" (need at least {MIN_SUPERSEDED_NORMATIVE_EDGES})",
        ),
        Check(
            "allocation_footnotes_exist",
            allocations > 0 and not missing,
            f"{allocations} allocation rows; footnotes referenced but absent: {missing or 'none'}",
        ),
        Check(
            "fts_matches_footnotes", fts_rows == len(footnotes), f"{fts_rows} FTS rows, {len(footnotes)} footnotes"
        ),
        Check("ingested_documents", ingested > 0, f"{ingested} ingested documents"),
    ]


def verify_against_manifest(conn: sqlite3.Connection, manifest: Manifest) -> list[Check]:
    """Checks that an existing corpus.db is the one this manifest produces."""
    meta = dict(conn.execute("SELECT key, value FROM corpus_meta").fetchall())
    stored_hash = meta.get("content_sha256", "")
    nodes = dict(conn.execute("SELECT doc_id, status FROM standards_nodes WHERE status != 'Unknown'").fetchall())
    expected = {doc.doc_id: doc.status for doc in manifest.all_documents}
    differing = sorted(d for d in expected.keys() | nodes.keys() if expected.get(d) != nodes.get(d))
    ingested = {row[0] for row in conn.execute("SELECT doc_id FROM standards_nodes WHERE ingested = 1")}
    return [
        Check(
            "manifest_sha256",
            meta.get("manifest_sha256") == manifest.sha256,
            "corpus.db was built from this manifest"
            if meta.get("manifest_sha256") == manifest.sha256
            else "corpus.db was built from a different manifest: rebuild",
        ),
        Check("content_sha256", content_sha256(conn) == stored_hash, f"stored {stored_hash[:16]}..."),
        Check("node_statuses", not differing, f"{len(differing)} documents differ: {differing[:5] or 'none'}"),
        Check(
            "ingested_set",
            ingested == {doc.doc_id for doc in manifest.documents},
            f"{len(ingested)} ingested documents in corpus.db, {len(manifest.documents)} in the manifest",
        ),
    ]


def failures(checks: list[Check]) -> list[Check]:
    return [check for check in checks if not check.ok]
