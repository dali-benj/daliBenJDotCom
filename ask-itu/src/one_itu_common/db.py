"""SQLite access for the two physically separate databases (SRS 5.5, SAD VC-03.1).

* corpus.db  : built offline by `ingest`, opened read-only and immutable at runtime.
* runtime.db : writable, WAL mode; API cache, audit log, replays and LLM usage counters.

All SQL in the project uses bound parameters (REQ-QA-006).
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

# --------------------------------------------------------------------------------------
# corpus.db
# --------------------------------------------------------------------------------------

CORPUS_SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rr_allocations (
    id                 INTEGER PRIMARY KEY,
    freq_start_mhz     REAL NOT NULL,
    freq_end_mhz       REAL NOT NULL,
    region             TEXT NOT NULL CHECK (region IN ('1', '2', '3')),
    services_json      TEXT NOT NULL,   -- [{"name","category":"primary"|"secondary","footnotes":[...]}]
    footnote_ids_json  TEXT NOT NULL,   -- every footnote attached to the row (service-level + band-level)
    band_footnote_ids_json TEXT NOT NULL DEFAULT '[]',  -- footnotes printed at the bottom of the cell
    edition            TEXT NOT NULL,   -- "2024"
    source_page        TEXT NOT NULL,   -- printed page label, e.g. "RR5-91"
    pdf_page           INTEGER,         -- 1-based page in the Volume 1 PDF
    band_label         TEXT,            -- band as printed, e.g. "3 400-3 600"
    CHECK (freq_end_mhz > freq_start_mhz)
);
CREATE INDEX IF NOT EXISTS idx_rr_alloc_band ON rr_allocations (freq_start_mhz, freq_end_mhz, region);

CREATE TABLE IF NOT EXISTS rr_footnotes (
    footnote_id     TEXT PRIMARY KEY,
    verbatim_text   TEXT NOT NULL,
    countries_json  TEXT NOT NULL DEFAULT '[]',
    cross_refs_json TEXT NOT NULL DEFAULT '{}',
    edition         TEXT NOT NULL,      -- "2024"
    source_page     TEXT NOT NULL,      -- printed page label, e.g. "RR5-93"
    pdf_page        INTEGER,            -- 1-based page in the Volume 1 PDF
    wrc_tag         TEXT,               -- conference that last revised the footnote, e.g. "WRC-23"
    lead_in         TEXT,               -- italic lead-in as printed, e.g. "Additional allocation"
    page_note       TEXT                -- text of a page note the footnote points to with "*", if any
);

CREATE VIRTUAL TABLE IF NOT EXISTS rr_clauses_fts USING fts5 (
    footnote_id,
    verbatim_text,
    countries_json,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS standards_nodes (
    doc_id        TEXT PRIMARY KEY,
    sector        TEXT NOT NULL CHECK (sector IN ('ITU-R', 'ITU-T', 'ITU-D', 'External')),
    title         TEXT NOT NULL,
    edition_date  TEXT,
    -- 'External' = not an ITU Recommendation/Report (3GPP, ETSI, IETF ...); 'Unknown' = cited but absent from the manifest
    status        TEXT NOT NULL CHECK (status IN ('In Force', 'Superseded', 'Withdrawn', 'External', 'Unknown')),
    superseded_by TEXT REFERENCES standards_nodes (doc_id),
    source_url    TEXT,
    node_kind     TEXT NOT NULL DEFAULT 'recommendation'
                  CHECK (node_kind IN ('recommendation', 'report', 'external')),
    in_force_edition TEXT,               -- label of the edition in force, e.g. "M.2150-3 (02/2026)"
    ingested      INTEGER NOT NULL DEFAULT 0 CHECK (ingested IN (0, 1))  -- 1 = PDF parsed, 0 = reference-only node
);

-- Edition history per Recommendation. Needed to tell "cites a superseded edition" from
-- "cites the edition in force" (REQ-FN-302).
CREATE TABLE IF NOT EXISTS standards_editions (
    doc_id        TEXT NOT NULL REFERENCES standards_nodes (doc_id),
    edition_label TEXT NOT NULL,          -- as cited, e.g. "2017" (ITU-T) or "M.2083-0" (ITU-R)
    edition_date  TEXT,                   -- "YYYY-MM"
    status        TEXT NOT NULL CHECK (status IN ('In Force', 'Superseded', 'Withdrawn')),
    source_url    TEXT,
    PRIMARY KEY (doc_id, edition_label)
);

CREATE TABLE IF NOT EXISTS citation_edges (
    id             INTEGER PRIMARY KEY,
    source_doc_id  TEXT NOT NULL REFERENCES standards_nodes (doc_id),
    target_doc_id  TEXT NOT NULL REFERENCES standards_nodes (doc_id),
    cited_edition  TEXT,                -- normalized: "2017" (year), "M.2150-2" (ITU-R revision), NULL = undated
    -- Resolved at ingestion against standards_editions:
    --   'In Force' | 'Superseded' | 'Withdrawn' = the cited edition was matched and has that status
    --   'Ambiguous' = several editions match and titles do not settle it; 'Unmatched' = no edition matches
    --   NULL = undated citation, or the target has no edition history
    cited_edition_status TEXT CHECK (cited_edition_status IN
                         ('In Force', 'Superseded', 'Withdrawn', 'Ambiguous', 'Unmatched')),
    cited_edition_date   TEXT,          -- "YYYY-MM" of the matched edition
    ref_type       TEXT NOT NULL CHECK (ref_type IN ('Normative', 'Informative')),
    source_section TEXT,                -- e.g. "clause 2", "Bibliography", "Annex 1", "recommends"
    excerpt        TEXT,                -- verbatim reference line from the PDF
    source_page    TEXT                 -- 1-based PDF page
);
CREATE INDEX IF NOT EXISTS idx_edges_source ON citation_edges (source_doc_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON citation_edges (target_doc_id);

CREATE TABLE IF NOT EXISTS term_definitions (
    id              INTEGER PRIMARY KEY,
    term_normalized TEXT NOT NULL,
    term_display    TEXT NOT NULL,
    doc_id          TEXT NOT NULL REFERENCES standards_nodes (doc_id),
    clause_ref      TEXT,
    definition_text TEXT NOT NULL,
    defined_in      TEXT,                 -- source tag when the document quotes another one, e.g. "ITU-T Y.3100"
    source_page     TEXT
);
CREATE INDEX IF NOT EXISTS idx_terms_norm ON term_definitions (term_normalized);
"""


def corpus_uri(path: Path) -> str:
    return f"file:{Path(path).resolve().as_posix()}?mode=ro&immutable=1"


def open_corpus(path: Path) -> sqlite3.Connection:
    """Open corpus.db read-only and immutable. Any write raises sqlite3.OperationalError (REQ-DB-001)."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"corpus.db not found at {path}. Build it with `python -m ingest.ingest` (see README)."
        )
    conn = sqlite3.connect(corpus_uri(path), uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def create_corpus_build_db(path: Path) -> sqlite3.Connection:
    """Writable connection used only by the offline ingestion CLI."""
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(CORPUS_SCHEMA)
    return conn


def corpus_meta(conn: sqlite3.Connection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM corpus_meta")}


# --------------------------------------------------------------------------------------
# runtime.db
# --------------------------------------------------------------------------------------

RUNTIME_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache (
    cache_key      TEXT PRIMARY KEY,
    source_system  TEXT NOT NULL,
    payload_json   TEXT NOT NULL,
    fetched_at_utc TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_expires ON api_cache (expires_at_utc);

CREATE TABLE IF NOT EXISTS audit_log (
    id                  INTEGER PRIMARY KEY,
    timestamp_utc       TEXT NOT NULL,
    session_hash        TEXT NOT NULL,
    tool_name           TEXT NOT NULL,
    latency_ms          REAL NOT NULL,
    cache_status        TEXT,
    verification_status TEXT,
    status_code         INTEGER NOT NULL DEFAULT 200,
    error_code          TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log (timestamp_utc);

CREATE TABLE IF NOT EXISTS demo_replays (
    prompt_id       TEXT PRIMARY KEY,
    prompt_text     TEXT NOT NULL,
    events_json     TEXT NOT NULL,
    captured_at_utc TEXT NOT NULL
);

-- Daily global LLM usage counter for the spend cap (REQ-QA-004).
CREATE TABLE IF NOT EXISTS llm_usage (
    day_utc       TEXT PRIMARY KEY,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    turns         INTEGER NOT NULL DEFAULT 0
);
"""


class RuntimeDB:
    """Thread-safe wrapper around the writable runtime.db (REQ-DB-002).

    One connection per process, guarded by a lock. Statements here take well under a
    millisecond, so callers may use it directly from async code.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        with self._lock:
            self._conn.executescript(RUNTIME_SCHEMA)

    def execute(self, sql: str, params: tuple | dict = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def pragma(self, name: str) -> str:
        row = self.query_one(f"PRAGMA {name}")  # name is a constant chosen by the caller, never user input
        return str(row[0]) if row else ""

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def fallback_runtime_db_path() -> Path:
    """runtime.db in a folder of the temp directory that belongs to the current user only (mode 0700).

    Used when the configured location is not writable (a read-only checkout). The folder name holds
    the uid and its owner is checked, so another local user cannot plant the database first.
    """
    import os
    import tempfile

    uid = os.getuid() if hasattr(os, "getuid") else 0
    folder = Path(tempfile.gettempdir()) / f"one-itu-gateway-{uid}"
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.lstat()
    if hasattr(os, "getuid") and (info.st_uid != uid or folder.is_symlink() or info.st_mode & 0o077):
        raise OSError(f"{folder} is not a private folder of this user")
    return folder / "runtime.db"
