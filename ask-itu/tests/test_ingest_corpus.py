"""Tests on the built `data/corpus.db` (skipped when it has not been built).

Each assertion is a fact that was read in the source PDFs or on the ITU pages on 2026-12-29:
Radio Regulations 2024 Article 5, 3 300-3 800 MHz, and the 20 Recommendations of the manifest
(SRS 7.3, REQ-FN-305, REQ-DB-003). The last test rebuilds the corpus twice from the PDFs to
show idempotence; it is skipped when `data/pdfs/` is absent.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ingest import ingest as ingest_cli
from ingest.corpus_store import content_sha256
from ingest.manifest import load_manifest
from one_itu_common.db import open_corpus

pytestmark = pytest.mark.corpus

FOOTNOTE_IDS = [
    "5.149", "5.282", "5.429", "5.429A", "5.429B", "5.429C", "5.429D", "5.429E", "5.429F", "5.429G", "5.430",
    "5.430A", "5.431", "5.431A", "5.431B", "5.432", "5.432A", "5.432B", "5.433", "5.433A", "5.433B", "5.434",
    "5.434A", "5.434B", "5.435", "5.435A", "5.435B",
]  # fmt: skip

# recs.md section 4.1: normative references from In Force documents to superseded editions.
SUPERSEDED_REFERENCES = [
    ("ITU-T Y.3100", "ITU-T Y.2012", "2006", "2006-09"),
    ("ITU-T Y.3102", "ITU-T Y.3150", "2018", "2018-01"),
    ("ITU-T Y.3112", "ITU-T Y.3150", "2018", "2018-01"),
    ("ITU-T Y.3151", "ITU-T Y.3150", "2018", "2018-01"),
    ("ITU-T Y.3152", "ITU-T Y.3150", "2018", "2018-01"),
    ("ITU-T Y.3151", "ITU-T G.7702", "2018", "2018-03"),
    ("ITU-R M.2012", "ITU-R M.2150", "M.2150-2", "2023-12"),
    ("ITU-R M.2070", "ITU-R SM.329", "SM.329-10", "2003-02"),
]


@pytest.fixture(scope="module")
def db(corpus_db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = open_corpus(corpus_db_path)
    yield conn
    conn.close()


def allocation(db: sqlite3.Connection, region: str, start: float, end: float) -> sqlite3.Row:
    row = db.execute(
        "SELECT * FROM rr_allocations WHERE region = ? AND freq_start_mhz = ? AND freq_end_mhz = ?", (region, start, end)
    ).fetchone()
    assert row is not None, f"no row for Region {region} {start}-{end} MHz"
    return row


def services(row: sqlite3.Row) -> dict[str, dict]:
    return {s["name"]: s for s in json.loads(row["services_json"])}


# ---- Radio Regulations -----------------------------------------------------------------


def test_thirteen_allocation_rows_cover_the_slice(db: sqlite3.Connection) -> None:
    rows = db.execute(
        "SELECT region, freq_start_mhz, freq_end_mhz, band_label, source_page, pdf_page, edition FROM rr_allocations ORDER BY id"
    ).fetchall()
    assert [(r["region"], r["band_label"]) for r in rows] == [
        ("1", "3 300-3 400"), ("2", "3 300-3 400"), ("3", "3 300-3 400"),
        ("2", "3 400-3 500"), ("3", "3 400-3 500"), ("1", "3 400-3 600"),
        ("2", "3 500-3 600"), ("3", "3 500-3 600"),
        ("2", "3 600-3 700"), ("3", "3 600-3 700"), ("1", "3 600-3 800"),
        ("2", "3 700-4 200"), ("3", "3 700-4 200"),
    ]  # fmt: skip
    assert {(r["source_page"], r["pdf_page"]) for r in rows} == {("RR5-91", 135), ("RR5-95", 139)}
    assert {r["edition"] for r in rows} == {"2024"}
    # Strict overlap: the neighbours 3 100-3 300 (all Regions) and 3 800-4 200 (Region 1) only touch the slice.
    assert all(r["freq_start_mhz"] < 3800 and r["freq_end_mhz"] > 3300 for r in rows)


def test_region_1_3400_3600_has_5_430a_on_mobile_and_band_footnote_5_431(db: sqlite3.Connection) -> None:
    row = allocation(db, "1", 3400, 3600)
    by_name = services(row)
    assert list(by_name) == ["FIXED", "FIXED-SATELLITE (space-to-Earth)", "MOBILE except aeronautical mobile", "Radiolocation"]
    assert by_name["MOBILE except aeronautical mobile"] == {
        "name": "MOBILE except aeronautical mobile", "category": "primary", "footnotes": ["5.430A"],
    }  # fmt: skip
    assert by_name["Radiolocation"]["category"] == "secondary"
    assert json.loads(row["band_footnote_ids_json"]) == ["5.431"]
    assert json.loads(row["footnote_ids_json"]) == ["5.430A", "5.431"]


def test_5_431b_sits_on_region_2_rows_only(db: sqlite3.Connection) -> None:
    holders = [
        (r["region"], r["band_label"])
        for r in db.execute("SELECT region, band_label, footnote_ids_json FROM rr_allocations ORDER BY id")
        if "5.431B" in json.loads(r["footnote_ids_json"])
    ]
    assert holders == [("2", "3 400-3 500"), ("2", "3 500-3 600")]
    mobile = services(allocation(db, "2", 3400, 3500))["MOBILE except aeronautical mobile"]
    assert mobile["footnotes"] == ["5.431A", "5.431B"]


def test_5_435a_belongs_to_mobile_in_region_1_3600_3800(db: sqlite3.Connection) -> None:
    row = allocation(db, "1", 3600, 3800)
    assert services(row)["MOBILE except aeronautical mobile"]["footnotes"] == ["5.433B", "5.434A", "5.434B", "5.435A"]
    assert json.loads(row["band_footnote_ids_json"]) == []


def test_merged_cell_3700_4200_gives_a_row_for_regions_2_and_3(db: sqlite3.Connection) -> None:
    region_2, region_3 = allocation(db, "2", 3700, 4200), allocation(db, "3", 3700, 4200)
    assert region_2["services_json"] == region_3["services_json"]
    assert services(region_2)["MOBILE except aeronautical mobile"]["footnotes"] == ["5.435B"]
    assert db.execute("SELECT count(*) FROM rr_allocations WHERE region = '1' AND freq_end_mhz = 4200").fetchone()[0] == 0


def test_secondary_services_keep_the_treaty_case(db: sqlite3.Connection) -> None:
    by_name = services(allocation(db, "3", 3400, 3500))
    assert by_name["Mobile"] == {"name": "Mobile", "category": "secondary", "footnotes": ["5.432", "5.432B"]}
    assert by_name["Amateur"]["category"] == "secondary" and by_name["FIXED"]["category"] == "primary"
    assert json.loads(allocation(db, "3", 3400, 3500)["band_footnote_ids_json"]) == ["5.282", "5.432A"]


def test_twenty_seven_footnotes_all_referenced_by_a_row(db: sqlite3.Connection) -> None:
    stored = [r[0] for r in db.execute("SELECT footnote_id FROM rr_clauses_fts ORDER BY rowid")]
    assert stored == FOOTNOTE_IDS
    referenced = {f for (ids,) in db.execute("SELECT footnote_ids_json FROM rr_allocations") for f in json.loads(ids)}
    assert referenced == set(FOOTNOTE_IDS)
    assert db.execute("SELECT count(*) FROM rr_footnotes").fetchone()[0] == 27


def test_footnote_5_430a_text_is_normalized_as_documented(db: sqlite3.Connection) -> None:
    row = db.execute("SELECT * FROM rr_footnotes WHERE footnote_id = '5.430A'").fetchone()
    text = row["verbatim_text"]
    assert text.startswith("The allocation of the frequency band 3 400-3 600 MHz to the mobile, except aeronautical mobile, service")
    assert "does not exceed \u2212154.5 dB(W/(m\u00b2 \u00b7 4 kHz)) for more than 20% of time" in text
    assert text.endswith("Table 21-4 of the Radio Regulations (Edition of 2004). (WRC-15)")
    assert "  " not in text and "5.430A" not in text
    assert (row["wrc_tag"], row["source_page"], row["pdf_page"], row["edition"]) == ("WRC-15", "RR5-93", 137, "2024")
    refs = json.loads(row["cross_refs_json"])
    assert refs["provisions"] == ["9.21", "9.17", "9.18"] and refs["tables"] == ["21-4"]
    assert json.loads(row["countries_json"]) == [] and row["lead_in"] is None and row["page_note"] is None


@pytest.mark.parametrize(("footnote_id", "count"), [("5.429", 43), ("5.433A", 15), ("5.435B", 15)])
def test_country_counts(db: sqlite3.Connection, footnote_id: str, count: int) -> None:
    row = db.execute("SELECT countries_json FROM rr_footnotes WHERE footnote_id = ?", (footnote_id,)).fetchone()
    assert len(json.loads(row[0])) == count


def test_lead_in_page_note_and_wrc_tags(db: sqlite3.Connection) -> None:
    row = db.execute("SELECT * FROM rr_footnotes WHERE footnote_id = '5.429'").fetchone()
    assert row["lead_in"] == "Additional allocation" and "Palestine*" in row["verbatim_text"]
    assert "Palestine" in json.loads(row["countries_json"])
    assert row["page_note"].startswith("Pursuant to Resolution 99 (Rev. Dubai, 2018) of the Plenipotentiary Conference")
    tags = dict(db.execute("SELECT coalesce(wrc_tag, 'none'), count(*) FROM rr_footnotes GROUP BY 1").fetchall())
    assert tags == {"WRC-07": 1, "WRC-15": 4, "WRC-19": 5, "WRC-23": 14, "none": 3}
    untagged = [r[0] for r in db.execute("SELECT footnote_id FROM rr_footnotes WHERE wrc_tag IS NULL ORDER BY 1")]
    assert untagged == ["5.282", "5.433", "5.435"]
    with_list = db.execute("SELECT count(*) FROM rr_footnotes WHERE countries_json != '[]'").fetchone()[0]
    assert with_list == 17


def test_fts_answers_country_and_phrase_queries(db: sqlite3.Connection) -> None:
    def search(query: str) -> list[str]:
        sql = "SELECT footnote_id FROM rr_clauses_fts WHERE rr_clauses_fts MATCH ? ORDER BY rowid"
        return [r[0] for r in db.execute(sql, (query,))]

    assert search("Kenya") == ["5.429", "5.429B", "5.434B"]
    assert "5.430A" in search('"power flux-density"')
    assert search('countries_json:"Trinidad and Tobago"') == ["5.435B"]
    assert search('footnote_id:"5.431B"') == ["5.431B"]  # a footnote number must be quoted: "." is FTS5 syntax
    assert search("Atlantis") == []


# ---- standards graph -------------------------------------------------------------------


def test_node_registry_matches_the_manifest(db: sqlite3.Connection, project_root: Path) -> None:
    manifest = load_manifest(project_root / "corpus_manifest.yaml")
    nodes = {r["doc_id"]: r for r in db.execute("SELECT * FROM standards_nodes")}
    assert set(nodes) == {d.doc_id for d in manifest.all_documents}  # nothing cited is missing from the manifest
    assert sorted(d for d, n in nodes.items() if n["ingested"]) == sorted(d.doc_id for d in manifest.documents)
    assert sum(n["ingested"] for n in nodes.values()) == 20
    assert db.execute("SELECT count(*) FROM standards_nodes WHERE status = 'Unknown'").fetchone()[0] == 0
    report = nodes["ITU-R Report M.2134"]
    assert (report["node_kind"], report["sector"], report["status"]) == ("report", "ITU-R", "In Force")
    m2150 = nodes["ITU-R M.2150"]
    assert (m2150["in_force_edition"], m2150["edition_date"], m2150["status"]) == ("M.2150-3 (02/2026)", "2026-02", "In Force")
    assert nodes["3GPP TS 22.261"]["status"] == "External" and nodes["3GPP TS 22.261"]["node_kind"] == "external"


def test_edition_history(db: sqlite3.Connection) -> None:
    def editions(doc_id: str) -> dict[str, tuple[str, str]]:
        sql = "SELECT edition_label, edition_date, status FROM standards_editions WHERE doc_id = ?"
        return {r[0]: (r[1], r[2]) for r in db.execute(sql, (doc_id,))}

    assert editions("ITU-T Y.3150") == {"2020": ("2020-09", "In Force"), "2018": ("2018-01", "Superseded")}
    assert editions("ITU-T Y.3112") == {"2018-12": ("2018-12", "In Force"), "2018-05": ("2018-05", "Superseded")}
    assert editions("ITU-T Y.3100") == {"2017": ("2017-09", "In Force"), "2017 Cor.1": ("2018-04", "In Force")}
    m2150 = editions("ITU-R M.2150")
    assert m2150["M.2150-3"] == ("2026-02", "In Force") and m2150["M.2150-2"] == ("2023-12", "Superseded")
    assert db.execute("SELECT count(*) FROM standards_editions").fetchone()[0] == 281


@pytest.mark.parametrize(("source", "target", "cited_edition", "edition_date"), SUPERSEDED_REFERENCES)
def test_superseded_reference_is_a_normative_edge(
    db: sqlite3.Connection, source: str, target: str, cited_edition: str, edition_date: str
) -> None:
    rows = db.execute(
        "SELECT e.cited_edition_status, e.cited_edition_date, e.excerpt, e.source_section, e.source_page, s.status"
        " FROM citation_edges e JOIN standards_nodes s ON s.doc_id = e.source_doc_id"
        " WHERE e.source_doc_id = ? AND e.target_doc_id = ? AND e.cited_edition = ? AND e.ref_type = 'Normative'",
        (source, target, cited_edition),
    ).fetchall()
    assert len(rows) == 1
    row = rows[0]
    assert (row["cited_edition_status"], row["cited_edition_date"], row["status"]) == ("Superseded", edition_date, "In Force")
    assert target.split()[-1] in row["excerpt"] and row["source_page"].isdigit()
    assert row["source_section"] == "clause 2" if source.startswith("ITU-T") else row["source_section"].startswith("Annex")


def test_superseded_edge_totals(db: sqlite3.Connection) -> None:
    counts = dict(
        db.execute(
            "SELECT ref_type, count(*) FROM citation_edges WHERE cited_edition_status = 'Superseded' GROUP BY ref_type"
        ).fetchall()
    )
    # 8 Recommendation targets plus Report ITU-R M.2039-3 cited by M.2101; 5 Bibliography entries.
    assert counts == {"Normative": 9, "Informative": 5}
    report = db.execute(
        "SELECT cited_edition, excerpt FROM citation_edges WHERE source_doc_id = 'ITU-R M.2101'"
        " AND target_doc_id = 'ITU-R Report M.2039' AND cited_edition_status = 'Superseded'"
    ).fetchone()
    assert report["cited_edition"] == "M.2039-3" and "Report ITU-R M.2039-3, note (27) to Table 2" in report["excerpt"]


def test_y3150_citing_y3112_2018_is_not_superseded(db: sqlite3.Connection) -> None:
    """Y.3112 has two 2018 editions; the cited title is that of the edition in force (12/18)."""
    row = db.execute(
        "SELECT * FROM citation_edges WHERE source_doc_id = 'ITU-T Y.3150' AND target_doc_id = 'ITU-T Y.3112'"
    ).fetchone()
    assert (row["cited_edition"], row["cited_edition_status"], row["cited_edition_date"]) == ("2018", "In Force", "2018-12")
    assert row["ref_type"] == "Normative" and "(2018), Framework for the support of network slicing" in row["excerpt"]


def test_unmatched_and_component_editions(db: sqlite3.Connection) -> None:
    unmatched = db.execute(
        "SELECT source_doc_id, target_doc_id, cited_edition FROM citation_edges"
        " WHERE cited_edition_status = 'Unmatched' ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in unmatched] == [("ITU-T Y.3130", "ITU-T Y.3011", "2011"), ("ITU-T Y.3152", "ITU-T Y.3100", "2018")]
    corrigendum = db.execute(
        "SELECT cited_edition_status, cited_edition_date FROM citation_edges WHERE source_doc_id = 'ITU-T Y.3151'"
        " AND target_doc_id = 'ITU-T Y.3100' AND cited_edition = '2017 Cor.1'"
    ).fetchone()
    assert tuple(corrigendum) == ("In Force", "2018-04")
    assert db.execute("SELECT count(*) FROM citation_edges WHERE cited_edition_status = 'Ambiguous'").fetchone()[0] == 0


def test_edition_written_two_ways_is_one_edition(db: sqlite3.Connection) -> None:
    """"ITU-R M.2083-0 (2015)" in eight ITU-T documents and "ITU-R M.2083 (2015)" in Y.3150."""
    cited = db.execute(
        "SELECT DISTINCT cited_edition FROM citation_edges WHERE target_doc_id = 'ITU-R M.2083' AND cited_edition IS NOT NULL"
    ).fetchall()
    assert [r[0] for r in cited] == ["M.2083-0"]
    undated = db.execute(
        "SELECT count(*) FROM citation_edges WHERE target_doc_id = 'ITU-R M.2083' AND cited_edition IS NULL"
        " AND cited_edition_status IS NULL AND source_doc_id LIKE 'ITU-R %'"
    ).fetchone()[0]
    assert undated == 4


def test_inconsistent_keys_point_at_one_node(db: sqlite3.Connection) -> None:
    def sources(target: str) -> list[str]:
        sql = "SELECT source_doc_id FROM citation_edges WHERE target_doc_id = ? ORDER BY id"
        return [r[0] for r in db.execute(sql, (target,))]

    assert sources("ITU-T Y Suppl. 44") == ["ITU-T Y.3101", "ITU-T Y.3150"]  # "Y-Sup.44" and "Y-Suppl.44"
    assert sources("ITU-T GSTR-TN5G") == ["ITU-T Y.3150", "ITU-T Y.3151"]  # "ITU-T TR GSTR-TN5G" and "GSTR-TN5G"
    assert sources("ITU-T Y.4406") == ["ITU-T Y.3100", "ITU-T Y.3104"]  # "Y.4406" and its other number "Y.2016"
    assert sources("IETF RFC 7047") == ["ITU-T Y.3151"]  # key "OVSDB"
    for alias in ("ITU-T Y-Sup.44", "ITU-T Y.2016", "RFC 6020", "OVSDB"):
        assert db.execute("SELECT count(*) FROM standards_nodes WHERE doc_id = ?", (alias,)).fetchone()[0] == 0


def test_edge_totals_and_sections(db: sqlite3.Connection) -> None:
    by_type = dict(db.execute("SELECT ref_type, count(*) FROM citation_edges GROUP BY ref_type").fetchall())
    assert by_type == {"Normative": 118, "Informative": 237}
    itu_t = dict(
        db.execute(
            "SELECT source_section, count(*) FROM citation_edges WHERE source_doc_id LIKE 'ITU-T %' GROUP BY 1"
        ).fetchall()
    )
    assert itu_t == {"clause 2": 78, "Bibliography": 115}
    mixed = db.execute(
        "SELECT count(*) FROM citation_edges WHERE (source_section IN ('clause 2', 'recommends') OR source_section LIKE 'Annex%'"
        " OR source_section LIKE 'Attachment%') != (ref_type = 'Normative')"
    ).fetchone()[0]
    assert mixed == 0
    duplicates = db.execute(
        "SELECT count(*) FROM (SELECT 1 FROM citation_edges GROUP BY source_doc_id, target_doc_id,"
        " coalesce(cited_edition, ''), ref_type HAVING count(*) > 1)"
    ).fetchone()[0]
    assert duplicates == 0
    assert db.execute("SELECT count(*) FROM citation_edges WHERE source_doc_id = target_doc_id").fetchone()[0] == 0


def test_definitions(db: sqlite3.Connection) -> None:
    assert db.execute("SELECT count(*), count(DISTINCT doc_id) FROM term_definitions").fetchone()[:2] == (150, 13)
    imt = {r["doc_id"]: r for r in db.execute("SELECT * FROM term_definitions WHERE term_normalized = 'imt-2020'")}
    assert len(imt) == 10
    y3100 = imt["ITU-T Y.3100"]
    assert (y3100["clause_ref"], y3100["source_page"], y3100["defined_in"]) == ("3.2.6", "9", "Based on ITU-R M.2083")
    assert y3100["definition_text"] == (
        "Systems, system components, and related aspects that support to provide far more enhanced capabilities "
        "than those described in [b-ITU-R M.1645]."
    )
    assert imt["ITU-T Y.3102"]["defined_in"] == "ITU-T Y.3100" and "related technologies that provide" in imt["ITU-T Y.3102"]["definition_text"]
    assert imt["ITU-T Y.3130"]["definition_text"].endswith("than those described in Recommendation ITU-R M.1645.")
    qoe = db.execute(
        "SELECT doc_id, defined_in, definition_text FROM term_definitions WHERE term_normalized = 'quality of experience' ORDER BY doc_id"
    ).fetchall()
    assert [(r[0], r[1]) for r in qoe] == [("ITU-T Y.3106", "ITU-T P.10"), ("ITU-T Y.3107", "ITU-T P.10")]
    assert qoe[0][2] != qoe[1][2]  # same cited source, two different texts
    assert db.execute("SELECT count(*) FROM term_definitions WHERE definition_text LIKE '%NOTE %\u2013%'").fetchone()[0] == 0


# ---- integrity and metadata ------------------------------------------------------------


def test_foreign_keys_and_integrity(db: sqlite3.Connection) -> None:
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert [r[0] for r in db.execute("PRAGMA integrity_check")] == ["ok"]
    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM rr_footnotes")  # read-only at runtime (REQ-DB-001)


def test_corpus_meta_states_the_boundary(db: sqlite3.Connection, project_root: Path) -> None:
    meta = dict(db.execute("SELECT key, value FROM corpus_meta").fetchall())
    assert (meta["rr_edition"], meta["rr_slice_start_mhz"], meta["rr_slice_end_mhz"]) == ("2024", "3300", "3800")
    assert meta["rr_source_url"] == "https://www.itu.int/pub/R-REG-RR-2024"
    assert meta["rr_title"] == "Radio Regulations - Volume 1 - Articles - Edition of 2024"
    assert meta["rr_pdf_sha256"] == "a19db60201342f44443143c01c528abe725b93cf133602631edaa2b6c9ba6a8f"
    assert meta["status_checked_utc"] == "2026-12-29" and meta["ingest_version"] and meta["built_utc"].endswith("Z")
    assert meta["manifest_sha256"] == load_manifest(project_root / "corpus_manifest.yaml").sha256
    assert json.loads(meta["counts_json"]) == {
        "rr_allocations": 13, "rr_footnotes": 27, "standards_nodes": 175, "standards_editions": 281,
        "citation_edges": 355, "term_definitions": 150, "ingested_documents": 20,
    }  # fmt: skip
    assert meta["content_sha256"] == content_sha256(db)


def test_check_mode_accepts_the_built_corpus(corpus_db_path: Path, project_root: Path) -> None:
    args = ["--check", "--manifest", str(project_root / "corpus_manifest.yaml"), "--out", str(corpus_db_path)]
    assert ingest_cli.main(args) == ingest_cli.EXIT_OK


def test_build_report_agrees_with_the_database(db: sqlite3.Connection, corpus_db_path: Path) -> None:
    report = json.loads(corpus_db_path.with_name("corpus_build_report.json").read_text(encoding="utf-8"))
    meta = dict(db.execute("SELECT key, value FROM corpus_meta").fetchall())
    assert report["content_sha256"] == meta["content_sha256"] and report["built_utc"] == meta["built_utc"]
    assert report["counts"] == json.loads(meta["counts_json"])
    assert all(check["ok"] for check in report["checks"])
    conflicts = report["conflicts"]
    assert len(conflicts["superseded_reference_normative"]) == 9 and len(conflicts["superseded_reference_informative"]) == 5
    assert [d["target"] for d in conflicts["version_drift_targets"]] == [
        "3GPP TS 22.261", "3GPP TS 23.501", "ETSI GS NFV 002", "ETSI GS NFV 003", "ITU-R M.2150", "ITU-T Y.3011", "ITU-T Y.3100",
    ]  # fmt: skip
    assert report["flagged"]["cited_but_absent_from_manifest"] == [] and report["flagged"]["radio_regulations"] == []
    markdown = corpus_db_path.with_name("corpus_build_report.md").read_text(encoding="utf-8")
    assert meta["content_sha256"] in markdown and "SUPERSEDED_REFERENCE, normative (9)" in markdown


def test_two_builds_from_the_pdfs_give_the_same_content_hash(
    db: sqlite3.Connection, project_root: Path, tmp_path: Path
) -> None:
    """REQ-FN-305: the ingestion is idempotent, and it reproduces the corpus that is on disk."""
    pdf_dir = project_root / "data" / "pdfs"
    if not (pdf_dir / "rr").is_dir() or not (pdf_dir / "recs").is_dir():
        pytest.skip("data/pdfs is absent (run: uv run python -m ingest.fetch_corpus)")
    manifest = load_manifest(project_root / "corpus_manifest.yaml")
    out = tmp_path / "corpus.db"
    first = ingest_cli.build_corpus(manifest, pdf_dir, out)
    second = ingest_cli.build_corpus(manifest, pdf_dir, out)  # second run replaces the first one's file
    assert first.ok and second.ok
    assert first.content_sha256 == second.content_sha256
    stored = db.execute("SELECT value FROM corpus_meta WHERE key = 'content_sha256'").fetchone()[0]
    assert first.content_sha256 == stored
