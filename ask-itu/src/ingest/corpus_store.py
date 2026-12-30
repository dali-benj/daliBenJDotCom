"""Writes the extracted rows into a corpus build database and fingerprints its content.

REQ-FN-305 asks for idempotent ingestion. Rows are inserted in a fixed order with explicit
ids, and `content_sha256` hashes every table row in a fixed order, so two builds from the same
PDFs and manifest can be compared by one value. The build time is the only thing that differs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from . import INGEST_VERSION
from .manifest import Manifest
from .rr_parser import AllocationRow, RrExtraction
from .rr_text import footnote_sort_key
from .standards import StandardsData

# Table -> ORDER BY columns. corpus_meta is hashed separately, without its volatile keys.
_HASHED_TABLES: tuple[tuple[str, str, str], ...] = (
    ("rr_allocations", "*", "id"),
    ("rr_footnotes", "*", "footnote_id"),
    ("rr_clauses_fts", "rowid, footnote_id, verbatim_text, countries_json", "rowid"),
    ("standards_nodes", "*", "doc_id"),
    ("standards_editions", "*", "doc_id, edition_label"),
    ("citation_edges", "*", "id"),
    ("term_definitions", "*", "id"),
)
_VOLATILE_META_KEYS = ("built_utc", "content_sha256")
_COUNTED_TABLES = (
    "rr_allocations",
    "rr_footnotes",
    "standards_nodes",
    "standards_editions",
    "citation_edges",
    "term_definitions",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_corpus(
    conn: sqlite3.Connection, manifest: Manifest, rr: RrExtraction, standards: StandardsData, built_utc: str
) -> str:
    """Insert every row in one transaction and return the content hash."""
    with conn:
        _write_radio_regulations(conn, manifest, rr)
        _write_standards(conn, standards)
        _write_meta(conn, _static_meta(manifest, conn))
        content_hash = content_sha256(conn)
        _write_meta(conn, {"built_utc": built_utc, "content_sha256": content_hash})
    return content_hash


def _write_radio_regulations(conn: sqlite3.Connection, manifest: Manifest, rr: RrExtraction) -> None:
    edition = manifest.radio_regulations.edition
    conn.executemany(
        "INSERT INTO rr_allocations (id, freq_start_mhz, freq_end_mhz, region, services_json, footnote_ids_json,"
        " band_footnote_ids_json, edition, source_page, pdf_page, band_label) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                row_id,
                row.freq_start_mhz,
                row.freq_end_mhz,
                row.region,
                _json(_services(row)),
                _json(row.footnote_ids),
                _json(list(row.band_footnotes)),
                edition,
                row.source_page,
                row.pdf_page,
                row.band_label,
            )
            for row_id, row in enumerate(rr.rows, start=1)
        ],
    )
    footnotes = sorted(rr.footnotes, key=lambda f: footnote_sort_key(f.footnote_id))
    conn.executemany(
        "INSERT INTO rr_footnotes (footnote_id, verbatim_text, countries_json, cross_refs_json, edition,"
        " source_page, pdf_page, wrc_tag, lead_in, page_note) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (f.footnote_id, f.verbatim_text, _json(list(f.countries)), _json(f.cross_refs), edition,
             f.source_page, f.pdf_page, f.wrc_tag, f.lead_in, f.page_note)
            for f in footnotes
        ],
    )  # fmt: skip
    # The FTS column keeps the schema's name, but holds the names as plain text so each one is a phrase.
    conn.executemany(
        "INSERT INTO rr_clauses_fts (rowid, footnote_id, verbatim_text, countries_json) VALUES (?,?,?,?)",
        [(n, f.footnote_id, f.verbatim_text, ", ".join(f.countries)) for n, f in enumerate(footnotes, start=1)],
    )


def _services(row: AllocationRow) -> list[dict[str, Any]]:
    return [{"name": s.name, "category": s.category, "footnotes": list(s.footnotes)} for s in row.services]


def _write_standards(conn: sqlite3.Connection, data: StandardsData) -> None:
    conn.executemany(
        "INSERT INTO standards_nodes (doc_id, sector, title, edition_date, status, source_url, node_kind,"
        " in_force_edition, ingested) VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (n.doc_id, n.sector, n.title, n.edition_date, n.status, n.source_url, n.node_kind,
             n.in_force_edition, n.ingested)
            for n in data.nodes
        ],
    )  # fmt: skip
    conn.executemany(
        "INSERT INTO standards_editions (doc_id, edition_label, edition_date, status, source_url) VALUES (?,?,?,?,?)",
        [(e.doc_id, e.edition_label, e.edition_date, e.status, e.source_url) for e in data.editions],
    )
    conn.executemany(
        "INSERT INTO citation_edges (id, source_doc_id, target_doc_id, cited_edition, cited_edition_status,"
        " cited_edition_date, ref_type, source_section, excerpt, source_page) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (edge_id, e.source_doc_id, e.target_doc_id, e.cited_edition, e.cited_edition_status,
             e.cited_edition_date, e.ref_type, e.source_section, e.excerpt, e.source_page)
            for edge_id, e in enumerate(data.edges, start=1)
        ],
    )  # fmt: skip
    conn.executemany(
        "INSERT INTO term_definitions (id, term_normalized, term_display, doc_id, clause_ref, definition_text,"
        " defined_in, source_page) VALUES (?,?,?,?,?,?,?,?)",
        [
            (def_id, d.term_normalized, d.term_display, d.doc_id, d.clause_ref, d.definition_text,
             d.defined_in, d.source_page)
            for def_id, d in enumerate(data.definitions, start=1)
        ],
    )  # fmt: skip


def _static_meta(manifest: Manifest, conn: sqlite3.Connection) -> dict[str, str]:
    """Facts Suites B and C quote when they state the corpus boundary (REQ-FN-205)."""
    rr = manifest.radio_regulations
    return {
        "rr_edition": rr.edition,
        "rr_title": rr.title,
        "rr_slice_start_mhz": f"{rr.slice_start_mhz:g}",
        "rr_slice_end_mhz": f"{rr.slice_end_mhz:g}",
        "rr_source_url": rr.landing_url,
        "rr_zip_url": rr.zip_url,
        "rr_pdf_sha256": rr.pdf_sha256,
        "status_checked_utc": manifest.status_checked_utc,
        "manifest_sha256": manifest.sha256,
        "ingest_version": INGEST_VERSION,
        "counts_json": _json(table_counts(conn)),
    }


def _write_meta(conn: sqlite3.Connection, values: dict[str, str]) -> None:
    conn.executemany("INSERT OR REPLACE INTO corpus_meta (key, value) VALUES (?, ?)", sorted(values.items()))


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    counts = {table: _count(conn, table) for table in _COUNTED_TABLES}
    ingested = conn.execute("SELECT count(*) FROM standards_nodes WHERE ingested = 1").fetchone()
    counts["ingested_documents"] = ingested[0]
    return counts


def _count(conn: sqlite3.Connection, table: str) -> int:
    # Table names come from the constants above, never from input.
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608


def content_sha256(conn: sqlite3.Connection) -> str:
    """SHA-256 over every row of every table in a fixed order, without the build time."""
    digest = hashlib.sha256()
    for table, columns, order in _HASHED_TABLES:
        digest.update(f"#{table}\n".encode())
        for row in conn.execute(f"SELECT {columns} FROM {table} ORDER BY {order}"):  # noqa: S608
            digest.update(_json(list(row)).encode())
            digest.update(b"\n")
    digest.update(b"#corpus_meta\n")
    for key, value in conn.execute("SELECT key, value FROM corpus_meta ORDER BY key"):
        if key not in _VOLATILE_META_KEYS:
            digest.update(_json([key, value]).encode())
            digest.update(b"\n")
    return digest.hexdigest()
