"""Build verification report (REQ-FN-305): counts, conflicts, flagged entries, content hash.

The numbers are read back from the built database, not from the parser's memory, so the report
describes what the gateway will serve. Written as `corpus_build_report.json` and `.md`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .corpus_store import table_counts
from .manifest import Manifest
from .rr_parser import RrExtraction
from .standards import StandardsData
from .verify import SUPERSEDED_EDGES_SQL, Check

_NO_STATUS = "not resolved (undated citation or no edition history)"


def build_report(
    conn: sqlite3.Connection,
    manifest: Manifest,
    rr: RrExtraction,
    standards: StandardsData,
    checks: list[Check],
    build_seconds: float,
) -> dict[str, Any]:
    meta = dict(conn.execute("SELECT key, value FROM corpus_meta").fetchall())
    return {
        "built_utc": meta["built_utc"],
        "build_seconds": round(build_seconds, 1),
        "ingest_version": meta["ingest_version"],
        "manifest_sha256": meta["manifest_sha256"],
        "content_sha256": meta["content_sha256"],
        "status_checked_utc": manifest.status_checked_utc,
        "counts": table_counts(conn),
        "radio_regulations": _radio_regulations(conn, manifest),
        "nodes": {
            "by_status": _count_by(conn, "standards_nodes", "status"),
            "by_kind": _count_by(conn, "standards_nodes", "node_kind"),
            "by_sector": _count_by(conn, "standards_nodes", "sector"),
            "ingested_by_sector": _count_by(conn, "standards_nodes", "sector", "WHERE ingested = 1"),
        },
        "editions": {
            "by_status": _count_by(conn, "standards_editions", "status"),
            "not_stored": standards.editions_not_stored,
        },
        "edges": {
            "by_ref_type": _count_by(conn, "citation_edges", "ref_type"),
            "by_cited_edition_status": _count_by(conn, "citation_edges", "cited_edition_status", none_label=_NO_STATUS),
            "both_ends_ingested": _scalar(
                conn,
                "SELECT count(*) FROM citation_edges e JOIN standards_nodes t ON t.doc_id = e.target_doc_id"
                " WHERE t.ingested = 1",
            ),
        },
        "definitions": _definitions(conn),
        "conflicts": {
            "superseded_reference_normative": _superseded(conn, "Normative"),
            "superseded_reference_informative": _superseded(conn, "Informative"),
            "version_drift_targets": _version_drift(conn),
            "normative_targets_not_ingested": _normative_targets_not_ingested(conn),
        },
        "flagged": {
            "radio_regulations": rr.problems,
            "documents": {doc_id: flags for doc_id, flags in standards.flags.items() if flags},
            "cited_but_absent_from_manifest": standards.unknown_targets,
            "edges_ambiguous_or_unmatched": _odd_edges(conn),
        },
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks],
    }


def write_report(report: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------------------


def _scalar(conn: sqlite3.Connection, sql: str) -> int:
    return conn.execute(sql).fetchone()[0]


def _count_by(
    conn: sqlite3.Connection, table: str, expression: str, where: str = "", none_label: str = "none"
) -> dict[str, int]:
    """Row counts per value. Table, expression and filter are constants of this module, never input."""
    sql = f"SELECT {expression}, count(*) FROM {table} {where} GROUP BY 1 ORDER BY 1 NULLS LAST"  # noqa: S608
    return {none_label if value is None else str(value): count for value, count in conn.execute(sql)}


def _radio_regulations(conn: sqlite3.Connection, manifest: Manifest) -> dict[str, Any]:
    rr = manifest.radio_regulations
    return {
        "edition": rr.edition,
        "slice_mhz": [rr.slice_start_mhz, rr.slice_end_mhz],
        "allocation_rows_by_region": _count_by(conn, "rr_allocations", "'Region ' || region"),
        "footnotes_by_wrc_tag": _count_by(conn, "rr_footnotes", "wrc_tag", none_label="no tag"),
        "footnotes_with_country_list": _scalar(conn, "SELECT count(*) FROM rr_footnotes WHERE countries_json != '[]'"),
        "footnote_ids": [row[0] for row in conn.execute("SELECT footnote_id FROM rr_clauses_fts ORDER BY rowid")],
    }


def _definitions(conn: sqlite3.Connection) -> dict[str, int]:
    per_term = "SELECT count(*) FROM (SELECT 1 FROM term_definitions GROUP BY term_normalized HAVING count(DISTINCT {}) > 1)"
    return {
        "total": _scalar(conn, "SELECT count(*) FROM term_definitions"),
        "distinct_terms": _scalar(conn, "SELECT count(DISTINCT term_normalized) FROM term_definitions"),
        "documents_with_definitions": _scalar(conn, "SELECT count(DISTINCT doc_id) FROM term_definitions"),
        "terms_defined_in_several_documents": _scalar(conn, per_term.format("doc_id")),
        "terms_with_differing_text": _scalar(conn, per_term.format("definition_text")),
    }


def _superseded(conn: sqlite3.Connection, ref_type: str) -> list[dict[str, Any]]:
    return [
        {
            "source": row[0],
            "target": row[1],
            "cited_edition": row[2],
            "cited_edition_date": row[3],
            "cited_edition_status": row[4],
            "in_force_edition": row[9],
            "section": row[6],
            "page": row[7],
            "excerpt": row[8],
        }
        for row in conn.execute(SUPERSEDED_EDGES_SQL, (ref_type,))
    ]


def _version_drift(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Targets that the corpus cites under more than one edition."""
    cited: dict[str, dict[str, list[str]]] = {}
    for target, edition, source in conn.execute(
        "SELECT target_doc_id, cited_edition, source_doc_id FROM citation_edges"
        " WHERE cited_edition IS NOT NULL ORDER BY target_doc_id, cited_edition, source_doc_id"
    ):
        sources = cited.setdefault(target, {}).setdefault(edition, [])
        if source not in sources:
            sources.append(source)
    return [{"target": target, "editions": editions} for target, editions in cited.items() if len(editions) > 1]


def _normative_targets_not_ingested(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT t.status, t.node_kind, count(*), count(DISTINCT t.doc_id) FROM citation_edges e"
        " JOIN standards_nodes t ON t.doc_id = e.target_doc_id"
        " WHERE e.ref_type = 'Normative' AND t.ingested = 0"
        " GROUP BY t.status, t.node_kind ORDER BY t.status, t.node_kind"
    ).fetchall()
    return {
        "edges": sum(row[2] for row in rows),
        "by_target_status_and_kind": [
            {"status": row[0], "node_kind": row[1], "edges": row[2], "targets": row[3]} for row in rows
        ],
    }


def _odd_edges(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return [
        {"source": r[0], "target": r[1], "cited_edition": r[2], "status": r[3], "ref_type": r[4], "excerpt": r[5]}
        for r in conn.execute(
            "SELECT source_doc_id, target_doc_id, cited_edition, cited_edition_status, ref_type, excerpt"
            " FROM citation_edges WHERE cited_edition_status IN ('Ambiguous', 'Unmatched') ORDER BY id"
        )
    ]


# ---------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------


def render_markdown(report: dict[str, Any]) -> str:
    sections = [
        _md_header(report),
        _md_radio_regulations(report),
        _md_graph(report),
        _md_conflicts(report["conflicts"]),
        _md_flagged(report),
    ]
    return "\n".join(line for section in sections for line in [*section, ""])


def _md_header(report: dict[str, Any]) -> list[str]:
    checks = [[c["name"], "pass" if c["ok"] else "FAIL", c["detail"]] for c in report["checks"]]
    return [
        "# Corpus build report",
        "",
        "Written by `python -m ingest.ingest`. The same data is in `corpus_build_report.json`.",
        "",
        f"- Built (UTC): {report['built_utc']}, in {report['build_seconds']} s, ingest version {report['ingest_version']}",
        f"- Content SHA-256: `{report['content_sha256']}`",
        f"- Manifest SHA-256: `{report['manifest_sha256']}`",
        f"- Publication statuses as printed on the ITU pages on {report['status_checked_utc']}",
        "",
        "## Checks",
        "",
        *_table(["Check", "Result", "Detail"], checks),
        "",
        "## Counts",
        "",
        *_table(["Table", "Rows"], [[name, value] for name, value in report["counts"].items()]),
    ]


def _md_radio_regulations(report: dict[str, Any]) -> list[str]:
    rr, counts = report["radio_regulations"], report["counts"]
    low, high = rr["slice_mhz"]
    return [
        f"## Radio Regulations {rr['edition']}, Article 5, {low:g}-{high:g} MHz",
        "",
        f"- Allocation rows: {counts['rr_allocations']} ({_inline(rr['allocation_rows_by_region'])})",
        f"- Footnotes: {counts['rr_footnotes']}, of which {rr['footnotes_with_country_list']} have a country list",
        f"- Footnotes by conference tag: {_inline(rr['footnotes_by_wrc_tag'])}",
        f"- Footnote numbers: {', '.join(rr['footnote_ids'])}",
    ]


def _md_graph(report: dict[str, Any]) -> list[str]:
    counts, nodes, edges = report["counts"], report["nodes"], report["edges"]
    return [
        "## Standards graph",
        "",
        f"- Nodes: {counts['standards_nodes']}, of which {counts['ingested_documents']} are parsed from a PDF"
        f" ({_inline(nodes['ingested_by_sector'])})",
        f"- Nodes by status: {_inline(nodes['by_status'])}",
        f"- Nodes by kind: {_inline(nodes['by_kind'])}",
        f"- Nodes by sector: {_inline(nodes['by_sector'])}",
        f"- Editions: {counts['standards_editions']} ({_inline(report['editions']['by_status'])})",
        f"- Citation edges: {counts['citation_edges']} ({_inline(edges['by_ref_type'])});"
        f" {edges['both_ends_ingested']} have both ends parsed from a PDF",
        f"- Edges by status of the cited edition: {_inline(edges['by_cited_edition_status'])}",
        f"- Definitions: {_inline(report['definitions'])}",
    ]


def _md_conflicts(conflicts: dict[str, Any]) -> list[str]:
    normative = conflicts["superseded_reference_normative"]
    informative = conflicts["superseded_reference_informative"]
    drift = conflicts["version_drift_targets"]
    not_ingested = conflicts["normative_targets_not_ingested"]
    drift_rows = [
        [d["target"], "; ".join(f"{edition} ({', '.join(sources)})" for edition, sources in d["editions"].items())]
        for d in drift
    ]
    not_ingested_rows = [
        [r["status"], r["node_kind"], r["edges"], r["targets"]] for r in not_ingested["by_target_status_and_kind"]
    ]
    return [
        "## Conflicts",
        "",
        f"### SUPERSEDED_REFERENCE, normative ({len(normative)})",
        "",
        *_superseded_table(normative),
        "",
        f"### Superseded editions cited informatively ({len(informative)})",
        "",
        *_superseded_table(informative),
        "",
        f"### VERSION_DRIFT targets ({len(drift)})",
        "",
        *_table(["Target", "Editions cited (citing documents)"], drift_rows),
        "",
        f"### Normative references to documents without a parsed PDF ({not_ingested['edges']} edges)",
        "",
        *_table(["Target status", "Kind", "Edges", "Distinct targets"], not_ingested_rows),
    ]


def _md_flagged(report: dict[str, Any]) -> list[str]:
    flagged = report["flagged"]
    not_stored = report["editions"]["not_stored"]
    odd = flagged["edges_ambiguous_or_unmatched"]
    return [
        "## Flagged",
        "",
        f"- Radio Regulations parser problems: {len(flagged['radio_regulations'])}",
        *[f"  - {problem}" for problem in flagged["radio_regulations"]],
        "- Documents cited but absent from the manifest (stored with status Unknown):"
        f" {len(flagged['cited_but_absent_from_manifest'])}",
        *[f"  - {doc_id}" for doc_id in flagged["cited_but_absent_from_manifest"]],
        f"- Manifest editions not stored (pre-published texts): {len(not_stored)}",
        *[f"  - {edition}" for edition in not_stored],
        f"- Edges whose cited edition is Ambiguous or Unmatched: {len(odd)}",
        *[
            f"  - {e['source']} -> {e['target']} ({e['cited_edition']}): {e['status']}, {e['ref_type']}. `{e['excerpt']}`"
            for e in odd
        ],
        "- Source-document errors and parser notes, per document:",
        *[f"  - {doc_id}: {flag}" for doc_id, flags in flagged["documents"].items() for flag in flags],
    ]


def _inline(values: dict[str, Any]) -> str:
    return ", ".join(f"{key.replace('_', ' ')}: {value}" for key, value in values.items()) or "none"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    if not rows:
        return ["None."]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return out


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _superseded_table(edges: list[dict[str, Any]]) -> list[str]:
    return _table(
        ["Source", "Target", "Cited edition", "Edition in force", "Where", "Verbatim"],
        [
            [
                e["source"],
                e["target"],
                f"{e['cited_edition']} ({e['cited_edition_date']}, {e['cited_edition_status']})",
                e["in_force_edition"],
                f"{e['section']}, PDF page {e['page']}",
                e["excerpt"],
            ]
            for e in edges
        ],
    )
