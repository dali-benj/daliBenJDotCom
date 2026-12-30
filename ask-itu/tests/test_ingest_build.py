"""Manifest loading, edition resolution, graph assembly, storage, verification and the build
procedure (REQ-FN-305, REQ-DB-003, SAD VC-03.3), on a cut-down manifest and hand-made parser
output. No PDF and no network are needed."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from ingest import ingest as ingest_cli
from ingest.corpus_store import content_sha256, write_corpus
from ingest.editions import AMBIGUOUS, UNMATCHED, ResolvedEdition, resolve_edition
from ingest.manifest import Manifest, ManifestError, load_manifest
from ingest.rec_common import INFORMATIVE, NORMATIVE, Citation, Definition, RecExtraction
from ingest.rr_parser import AllocationRow, Footnote, RrExtraction
from ingest.rr_text import Service, extract_cross_refs
from ingest.standards import IngestError, StandardsData, build_standards, require_file
from ingest.verify import failures, verify_against_manifest, verify_corpus
from one_itu_common.db import create_corpus_build_db

BUILT_UTC = "2026-12-29T12:00:00Z"


@pytest.fixture(scope="module")
def manifest_path(fixtures_dir: Path) -> Path:
    return fixtures_dir / "ingest" / "mini_manifest.yaml"


@pytest.fixture(scope="module")
def manifest(manifest_path: Path) -> Manifest:
    return load_manifest(manifest_path)


def cite(target: str, *, year: str | None = None, revision: str | None = None, component: str | None = None,
         title: str | None = None, ref_type: str = NORMATIVE, kind: str = "recommendation") -> Citation:  # fmt: skip
    section = "clause 2" if ref_type == NORMATIVE else "Bibliography"
    excerpt = f"[{target}] Recommendation {target} ({year or revision or 'undated'})"
    return Citation(target, kind, ref_type, section, 7, excerpt, revision, year, component, title)


def resolve(manifest: Manifest, citation: Citation) -> ResolvedEdition:
    targets = {doc.doc_id: doc for doc in manifest.all_documents}
    return resolve_edition(citation, targets.get(citation.target_key))


# ---- manifest --------------------------------------------------------------------------


def test_manifest_loads_documents_editions_and_aliases(manifest: Manifest) -> None:
    assert [d.doc_id for d in manifest.documents] == ["ITU-T Y.3102", "ITU-T Y.3150"]
    assert all(d.ingested for d in manifest.documents) and not any(d.ingested for d in manifest.reference_only)
    assert (manifest.radio_regulations.slice_start_mhz, manifest.radio_regulations.slice_end_mhz) == (3300.0, 3800.0)
    assert manifest.status_checked_utc == "2026-12-29"
    index = manifest.alias_index()
    assert index["ITU-T Y.2016"] == "ITU-T Y.4406"
    assert index["ITU-T Y-Sup.44"] == index["ITU-T Y-Suppl.44"] == "ITU-T Y Suppl. 44"
    assert len(manifest.sha256) == 64


def test_edition_storage_rules(manifest: Manifest) -> None:
    docs = {d.doc_id: d for d in manifest.all_documents}
    m2083 = docs["ITU-R M.2083"]
    assert [e.cite_as for e in m2083.stored_editions] == ["M.2083-0"]  # the pre-published text is not stored
    g7702 = {e.cite_as: e for e in docs["ITU-T G.7702"].stored_editions}
    assert g7702["2022 Amd.2"].stored_status == "In Force"  # printed as "In force (prepublished)"
    assert not g7702["2022 Amd.2"].is_base
    y3150 = docs["ITU-T Y.3150"]
    assert y3150.edition_url(y3150.editions[1]) == "https://www.itu.int/rec/T-REC-Y.3150-201801-S"
    report = docs["ITU-R Report M.2039"]
    assert report.edition_url(report.editions[1]) == "https://www.itu.int/pub/R-REP-M.2039"
    assert report.editions[1].date == "2014"  # the Report page gives no month; YAML must not turn it into a number


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("status: In Force\n    in_force_edition: Y.3102", "status: Active\n    in_force_edition: Y.3102", "status 'Active'"),
        ("https://www.itu.int/rec/dologin_pub.asp?lang=e&id=T-REC-Y.3102", "https://example.org/x?id=T-REC-Y.3102", "pdf_url must be"),
        ("local_file: T-REC-Y.3102-201805-I.pdf", "local_file: ../T-REC-Y.3102-201805-I.pdf", "bare file name"),
        ("      - ITU-T Y-Suppl.44", "      - ITU-T Y.2016", "used by both"),
        ("cite_as: 2018-05", "cite_as: 2018-12", "share the same cite_as"),
        ("    end_mhz: 3800", "    end_mhz: 3300", "end_mhz must be greater"),
        ("sha256: '2222222222222222222222222222222222222222222222222222222222222222'", "sha256: abc", "64 lower-case hex"),
    ],
)  # fmt: skip
def test_manifest_errors_are_reported(manifest_path: Path, tmp_path: Path, old: str, new: str, message: str) -> None:
    text = manifest_path.read_text(encoding="utf-8")
    assert old in text
    broken = tmp_path / "manifest.yaml"
    broken.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ManifestError, match=message):
        load_manifest(broken)


def test_missing_manifest_is_a_manifest_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="cannot read manifest"):
        load_manifest(tmp_path / "absent.yaml")


def test_project_manifest_is_valid(project_root: Path) -> None:
    project = load_manifest(project_root / "corpus_manifest.yaml")
    assert len(project.documents) == 20
    assert {d.sector for d in project.documents} == {"ITU-R", "ITU-T"}
    assert all(d.status == "External" for d in project.reference_only if d.node_kind == "external")
    assert all(d.doc_id.startswith("ITU-R Report ") for d in project.reference_only if d.node_kind == "report")
    assert project.status_checked_utc == "2026-12-29"
    assert project.alias_index()["OVSDB"] == "IETF RFC 7047"


# ---- edition resolution ----------------------------------------------------------------


def test_unique_year_match_superseded_and_in_force(manifest: Manifest) -> None:
    assert resolve(manifest, cite("ITU-T Y.3150", year="2018")) == ResolvedEdition("2018", "Superseded", "2018-01")
    assert resolve(manifest, cite("ITU-T Y.3150", year="2020")) == ResolvedEdition("2020", "In Force", "2020-09")


def test_two_editions_in_one_year_are_settled_by_title(manifest: Manifest) -> None:
    """Y.3150 (09/20) cites Y.3112 (2018) with the title of the 12/18 edition: not a conflict."""
    in_force = cite("ITU-T Y.3112", year="2018", title="Framework for the support of network slicing in the IMT-2020 network")
    assert resolve(manifest, in_force) == ResolvedEdition("2018", "In Force", "2018-12")
    superseded = cite("ITU-T Y.3112", year="2018", title="Framework for the support of Multiple Network-slicing")
    assert resolve(manifest, superseded) == ResolvedEdition("2018", "Superseded", "2018-05")


@pytest.mark.parametrize("title", [None, "Network slicing framework"])
def test_two_editions_in_one_year_without_a_matching_title_are_ambiguous(manifest: Manifest, title: str | None) -> None:
    assert resolve(manifest, cite("ITU-T Y.3112", year="2018", title=title)) == ResolvedEdition("2018", AMBIGUOUS, None)


def test_year_without_an_edition_is_unmatched(manifest: Manifest) -> None:
    """Y.3152 cites Y.3100 (2018): only Corrigendum 1 was approved in 2018, and it is not a full edition."""
    assert resolve(manifest, cite("ITU-T Y.3100", year="2018")) == ResolvedEdition("2018", UNMATCHED, None)
    assert resolve(manifest, cite("ITU-T Y.3011", year="2011")) == ResolvedEdition("2011", UNMATCHED, None)


def test_corrigendum_matches_its_own_edition_row(manifest: Manifest) -> None:
    cited = cite("ITU-T Y.3100", year="2017", component="Cor.1")
    assert resolve(manifest, cited) == ResolvedEdition("2017 Cor.1", "In Force", "2018-04")
    assert resolve(manifest, cite("ITU-T Y.3100", year="2017", component="Amd.1")).status == UNMATCHED


def test_itu_r_revision_and_year_forms_name_the_same_edition(manifest: Manifest) -> None:
    by_revision = resolve(manifest, cite("ITU-R M.2083", revision="M.2083-0", year="2015"))
    by_year = resolve(manifest, cite("ITU-R M.2083", year="2015"))
    assert by_revision == by_year == ResolvedEdition("M.2083-0", "In Force", "2015-09")
    assert resolve(manifest, cite("ITU-R M.2150", revision="M.2150-2")) == ResolvedEdition("M.2150-2", "Superseded", "2023-12")
    assert resolve(manifest, cite("ITU-R M.2150", revision="M.2150-9")) == ResolvedEdition("M.2150-9", UNMATCHED, None)
    report = cite("ITU-R Report M.2039", revision="M.2039-3", kind="report")
    assert resolve(manifest, report) == ResolvedEdition("M.2039-3", "Superseded", "2014")


def test_undated_and_no_history_stay_unresolved(manifest: Manifest) -> None:
    assert resolve(manifest, cite("ITU-R M.2150")) == ResolvedEdition(None, None, None)
    assert resolve(manifest, cite("3GPP TS 22.261", year="2017", kind="external")) == ResolvedEdition("2017", None, None)
    assert resolve(manifest, cite("ITU-T Y.9999", year="2019")) == ResolvedEdition("2019", None, None)


# ---- graph assembly --------------------------------------------------------------------


def extractions() -> dict[str, RecExtraction]:
    y3102 = RecExtraction(
        citations=[
            cite("ITU-T Y.3150", year="2018"),
            cite("ITU-T Y.3150", year="2018"),  # repeated entry: one edge
            cite("ITU-T Y.3102", year="2018"),  # self-citation: no edge
            cite("ITU-T Y.2016", year="2009"),  # dual number, alias of Y.4406
            cite("ITU-R M.2083", revision="M.2083-0", year="2015"),
            cite("ITU-T Y-Sup.44", year="2017", ref_type=INFORMATIVE, kind="external"),
            cite("ITU-T Y.9999", year="2019", title="A document missing from the manifest", ref_type=INFORMATIVE),
        ],
        definitions=[
            Definition("IMT-2020", "imt-2020", "3.1.3", "Systems, system components, and related technologies.", "ITU-T Y.3100", None, 7),
            Definition("functional entity", "functional entity", "3.2.1", "An entity.", None, "b-ITU-T Y.2016", 8),
            Definition("slice", "slice", "3.2.2", "A logical network.", None, None, 8),
        ],
        flags=["clause 2 [ITU-T Y.2016]: dual-numbered (ITU-T Y.4406/ITU-T Y.2016)"],
    )
    y3150 = RecExtraction(
        citations=[
            cite("ITU-T G.7702", year="2018"),
            cite("ITU-T Y.3112", year="2018", title="Framework for the support of network slicing in the IMT-2020 network"),
            cite("ITU-R M.2083", year="2015"),
            cite("ITU-T Y-Suppl.44", year="2017", ref_type=INFORMATIVE, kind="external"),
            cite("ITU-T G.7702", year="2018", ref_type=INFORMATIVE),
        ]
    )
    return {"ITU-T Y.3102": y3102, "ITU-T Y.3150": y3150}


@pytest.fixture(scope="module")
def standards(manifest: Manifest) -> StandardsData:
    return build_standards(manifest, extractions())


def test_nodes_come_from_the_manifest_plus_unknown_targets(manifest: Manifest, standards: StandardsData) -> None:
    nodes = {n.doc_id: n for n in standards.nodes}
    assert len(nodes) == len(manifest.all_documents) + 1
    assert (nodes["ITU-T Y.3102"].ingested, nodes["ITU-T Y.3112"].ingested) == (1, 0)
    assert nodes["ITU-R Report M.2039"].node_kind == "report"
    unknown = nodes["ITU-T Y.9999"]
    assert (unknown.status, unknown.sector, unknown.title) == ("Unknown", "ITU-T", "A document missing from the manifest")
    assert standards.unknown_targets == ["ITU-T Y.9999"]


def test_editions_are_stored_under_their_citation_label(standards: StandardsData) -> None:
    labels = {(e.doc_id, e.edition_label): e.status for e in standards.editions}
    assert labels[("ITU-T Y.3150", "2018")] == "Superseded"
    assert labels[("ITU-T Y.3112", "2018-05")] == "Superseded" and labels[("ITU-T Y.3112", "2018-12")] == "In Force"
    assert labels[("ITU-T Y.3100", "2017 Cor.1")] == "In Force"
    assert ("ITU-R M.2083", "M.5/BL/22") not in labels
    assert standards.editions_not_stored == ["ITU-R M.2083: M.5/BL/22 (09/2015) (Pre-published)"]


def test_edges_are_resolved_deduplicated_and_alias_mapped(standards: StandardsData) -> None:
    edges = [(e.source_doc_id, e.target_doc_id, e.cited_edition, e.cited_edition_status, e.ref_type) for e in standards.edges]
    assert edges == [
        ("ITU-T Y.3102", "ITU-T Y.3150", "2018", "Superseded", NORMATIVE),
        ("ITU-T Y.3102", "ITU-T Y.4406", "2009", "In Force", NORMATIVE),
        ("ITU-T Y.3102", "ITU-R M.2083", "M.2083-0", "In Force", NORMATIVE),
        ("ITU-T Y.3102", "ITU-T Y Suppl. 44", "2017", None, INFORMATIVE),
        ("ITU-T Y.3102", "ITU-T Y.9999", "2019", None, INFORMATIVE),
        ("ITU-T Y.3150", "ITU-T G.7702", "2018", "Superseded", NORMATIVE),
        ("ITU-T Y.3150", "ITU-T Y.3112", "2018", "In Force", NORMATIVE),
        ("ITU-T Y.3150", "ITU-R M.2083", "M.2083-0", "In Force", NORMATIVE),
        ("ITU-T Y.3150", "ITU-T Y Suppl. 44", "2017", None, INFORMATIVE),
        ("ITU-T Y.3150", "ITU-T G.7702", "2018", "Superseded", INFORMATIVE),  # same target, other ref_type: kept
    ]
    assert standards.edges[6].cited_edition_date == "2018-12"
    assert standards.edges[0].source_page == "7" and standards.edges[0].source_section == "clause 2"


def test_definition_sources(standards: StandardsData) -> None:
    assert [(d.term_display, d.doc_id, d.defined_in) for d in standards.definitions] == [
        ("IMT-2020", "ITU-T Y.3102", "ITU-T Y.3100"),
        ("functional entity", "ITU-T Y.3102", "Based on ITU-T Y.4406"),  # alias resolved, "b-" removed
        ("slice", "ITU-T Y.3102", None),
    ]


# ---- storage, hash, verification -------------------------------------------------------


def radio_regulations() -> RrExtraction:
    text = (
        "Different category of service: in Korea (Rep. of), Japan and Kenya, the allocation of the frequency band "
        "3 400-3 500 MHz to the mobile service is on a primary basis (see No. 5.33). (WRC-19)"
    )
    row = AllocationRow(
        3400.0, 3600.0, "1", "3 400-3 600",
        (Service("FIXED", "primary", ()), Service("MOBILE except aeronautical mobile", "primary", ("5.430A",))),
        ("5.431",), "RR5-91", 135,
    )  # fmt: skip
    footnotes = [
        Footnote("5.431", "Additional allocation: text. (WRC-19)", (), extract_cross_refs(""), "RR5-93", 137, "WRC-19", "Additional allocation", None),
        Footnote("5.430A", text, ("Korea (Rep. of)", "Japan", "Kenya"), extract_cross_refs(text), "RR5-93", 137, "WRC-19", None, None),
    ]  # fmt: skip
    return RrExtraction(rows=[row], footnotes=footnotes)


def build_db(path: Path, manifest: Manifest, standards: StandardsData, rr: RrExtraction | None = None) -> sqlite3.Connection:
    conn = create_corpus_build_db(path)
    write_corpus(conn, manifest, rr or radio_regulations(), standards, BUILT_UTC)
    return conn


def test_written_corpus_passes_every_check(tmp_path: Path, manifest: Manifest, standards: StandardsData) -> None:
    conn = build_db(tmp_path / "corpus.build.db", manifest, standards)
    assert failures(verify_corpus(conn)) == []
    assert failures(verify_against_manifest(conn, manifest)) == []
    row = conn.execute("SELECT * FROM rr_allocations").fetchone()
    assert row["footnote_ids_json"] == '["5.430A","5.431"]' and row["band_footnote_ids_json"] == '["5.431"]'
    assert row["services_json"].startswith('[{"name":"FIXED","category":"primary","footnotes":[]}')
    assert [r[0] for r in conn.execute("SELECT footnote_id FROM rr_footnotes ORDER BY rowid")] == ["5.430A", "5.431"]
    hits = conn.execute("SELECT footnote_id FROM rr_clauses_fts WHERE rr_clauses_fts MATCH 'Kenya'").fetchall()
    assert [h[0] for h in hits] == ["5.430A"]
    meta = dict(conn.execute("SELECT key, value FROM corpus_meta").fetchall())
    assert meta["rr_slice_start_mhz"] == "3300" and meta["rr_slice_end_mhz"] == "3800" and meta["rr_edition"] == "2024"
    assert meta["manifest_sha256"] == manifest.sha256 and meta["built_utc"] == BUILT_UTC
    assert meta["content_sha256"] == content_sha256(conn)
    assert {"rr_title", "rr_source_url", "rr_pdf_sha256", "status_checked_utc", "ingest_version", "counts_json"} <= set(meta)
    conn.close()


def test_content_hash_ignores_build_time_and_sees_content(tmp_path: Path, manifest: Manifest, standards: StandardsData) -> None:
    """REQ-FN-305 idempotence: the same input gives the same hash at any build time."""
    first = build_db(tmp_path / "a.db", manifest, standards)
    second = create_corpus_build_db(tmp_path / "b.db")
    write_corpus(second, manifest, radio_regulations(), standards, "2031-01-01T00:00:00Z")
    assert content_sha256(first) == content_sha256(second)
    changed = replace(standards, edges=[replace(standards.edges[0], cited_edition_status="In Force"), *standards.edges[1:]])
    third = build_db(tmp_path / "c.db", manifest, changed)
    assert content_sha256(third) != content_sha256(first)
    for conn in (first, second, third):
        conn.close()


def test_foreign_keys_reject_an_edge_to_a_missing_node(tmp_path: Path, manifest: Manifest, standards: StandardsData) -> None:
    """REQ-DB-003: with foreign keys on, an orphan edge cannot be written."""
    orphan = replace(standards.edges[0], target_doc_id="ITU-T Y.0000")
    conn = create_corpus_build_db(tmp_path / "corpus.build.db")
    with pytest.raises(sqlite3.IntegrityError):
        write_corpus(conn, manifest, radio_regulations(), replace(standards, edges=[orphan]), BUILT_UTC)
    assert conn.execute("SELECT count(*) FROM standards_nodes").fetchone()[0] == 0  # the transaction rolled back
    conn.close()


def test_verification_catches_missing_footnotes_and_too_few_conflicts(
    tmp_path: Path, manifest: Manifest, standards: StandardsData
) -> None:
    rr = radio_regulations()
    rr.footnotes = rr.footnotes[1:]  # 5.431 is referenced by the row but has no paragraph
    no_conflicts = replace(standards, edges=[e for e in standards.edges if e.cited_edition_status != "Superseded"])
    conn = build_db(tmp_path / "corpus.build.db", manifest, no_conflicts, rr)
    assert {c.name for c in failures(verify_corpus(conn))} == {"superseded_normative_edges", "allocation_footnotes_exist"}
    conn.close()


def test_check_detects_a_different_manifest(tmp_path: Path, manifest: Manifest, standards: StandardsData) -> None:
    conn = build_db(tmp_path / "corpus.build.db", manifest, standards)
    other = replace(manifest, sha256="f" * 64, documents=manifest.documents[:1])
    assert {c.name for c in failures(verify_against_manifest(conn, other))} == {"manifest_sha256", "node_statuses", "ingested_set"}
    conn.close()


# ---- build procedure and CLI -----------------------------------------------------------


@pytest.fixture
def patched_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the two PDF readers of the CLI with the hand-made parser output."""
    monkeypatch.setattr(ingest_cli, "_parse_rr", lambda manifest, pdf_dir: radio_regulations())
    monkeypatch.setattr(ingest_cli, "parse_recommendations", lambda manifest, recs_dir: extractions())


def test_build_replaces_the_corpus_and_writes_the_report(
    tmp_path: Path, manifest_path: Path, patched_parsers: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "data" / "corpus.db"
    args = ["--manifest", str(manifest_path), "--pdf-dir", str(tmp_path), "--out", str(out)]
    assert ingest_cli.main(args) == ingest_cli.EXIT_OK
    assert out.is_file() and not out.with_name("corpus.build.db").exists()
    report = out.with_name("corpus_build_report.md").read_text(encoding="utf-8")
    assert "SUPERSEDED_REFERENCE, normative (2)" in report and "ITU-T Y.9999" in report
    assert out.with_name("corpus_build_report.json").is_file()
    first_hash = capsys.readouterr().out.split("content_sha256 ")[1].split()[0]
    assert ingest_cli.main(args) == ingest_cli.EXIT_OK  # second run over the existing corpus.db
    assert capsys.readouterr().out.split("content_sha256 ")[1].split()[0] == first_hash
    assert ingest_cli.main([*args, "--check"]) == ingest_cli.EXIT_OK


def test_failed_verification_leaves_the_old_corpus_untouched(
    tmp_path: Path, manifest_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ingest_cli, "_parse_rr", lambda manifest, pdf_dir: radio_regulations())
    monkeypatch.setattr(ingest_cli, "parse_recommendations", lambda manifest, recs_dir: {"ITU-T Y.3102": RecExtraction()})
    out = tmp_path / "corpus.db"
    out.write_bytes(b"previous corpus")
    code = ingest_cli.main(["--manifest", str(manifest_path), "--pdf-dir", str(tmp_path), "--out", str(out)])
    assert code == ingest_cli.EXIT_CHECK_FAILED
    assert out.read_bytes() == b"previous corpus"
    assert not out.with_name("corpus_build_report.md").exists()
    captured = capsys.readouterr()
    assert "FAIL  superseded_normative_edges" in captured.out and "was not replaced" in captured.err


def test_missing_or_wrong_pdf_stops_the_build_with_a_clear_message(
    tmp_path: Path, manifest_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "corpus.db"
    code = ingest_cli.main(["--manifest", str(manifest_path), "--pdf-dir", str(tmp_path), "--out", str(out)])
    assert code == ingest_cli.EXIT_INPUT_ERROR and not out.exists()
    assert "Radio Regulations Volume 1 PDF is missing: rr-vol-1.pdf" in capsys.readouterr().err
    wrong = tmp_path / "wrong.pdf"
    wrong.write_bytes(b"%PDF-1.6 not the file the manifest names")
    with pytest.raises(IngestError, match="does not match the SHA-256"):
        require_file(wrong, "0" * 64, "PDF of ITU-T Y.3102")


def test_check_without_a_corpus_and_with_a_bad_manifest(tmp_path: Path, manifest_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = ["--manifest", str(manifest_path), "--out", str(tmp_path / "absent.db"), "--check"]
    assert ingest_cli.main(missing) == ingest_cli.EXIT_INPUT_ERROR
    assert "does not exist" in capsys.readouterr().err
    assert ingest_cli.main(["--manifest", str(tmp_path / "absent.yaml")]) == ingest_cli.EXIT_INPUT_ERROR
    assert "cannot read manifest" in capsys.readouterr().err
