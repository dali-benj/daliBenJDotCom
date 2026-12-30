"""Suite C against the real corpus, through the in-memory MCP client (REQ-FN-301..304, REQ-SW-006, REQ-PF-001).

Every expected value below was read in data/corpus.db and data/corpus_build_report.md on 2026-12-29.
The server is private to this module and has only Suite C registered.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from mcp_server.governance import AuditLog, Envelope, GovernedMCPServer, serialized_size
from mcp_server.runtime import Runtime, get_runtime, set_runtime
from mcp_server.suites import conflict_mapper
from mcp_server.suites.graph_store import citation_graph
from one_itu_common.config import load_settings

pytestmark = [pytest.mark.anyio, pytest.mark.corpus]

MARGIN = 2048
NODE_KEYS = {
    "id", "label", "sector", "kind", "title", "status", "edition", "ingested", "is_seed", "source_url", "conflict_count",
}
EDGE_KEYS = {
    "id", "source", "target", "ref_type", "cited_edition", "cited_edition_status", "conflict", "severity",
    "source_section", "source_page", "excerpt", "anchor",
}
SUMMARY_KEYS = {
    "nodes", "edges", "superseded_references", "version_drifts", "unresolved_references", "omitted_nodes", "omitted_edges",
}
STATUSES = {"In Force", "Superseded", "Withdrawn", "External", "Unknown"}
TEN_SEEDS = [f"ITU-T Y.{n}" for n in (3100, 3101, 3102, 3104, 3106, 3107, 3110, 3111, 3112, 3150)]


@pytest.fixture
def runtime(corpus_db_path: Path, tmp_path: Path):
    """A Runtime on the real corpus, installed as the process runtime for one test."""
    previous = get_runtime()
    current = Runtime(replace(load_settings(), corpus_db=corpus_db_path, runtime_db=tmp_path / "runtime.db"))
    set_runtime(current)
    yield current
    set_runtime(previous)


@pytest.fixture
async def client(runtime: Runtime):
    server = GovernedMCPServer(
        "suite-c", version="0", log_level="ERROR", subscriptions=False,
        audit=AuditLog(None, "salt", 90), max_payload_bytes=runtime.settings.max_payload_bytes,
    )
    conflict_mapper.register(server)
    async with Client(server) as c:
        yield c
    await runtime.aclose()


async def call(client: Client, tool: str, **arguments: Any) -> Envelope:
    result = await client.call_tool(tool, arguments)
    return Envelope.model_validate(result.structured_content)


def conflicts(env: Envelope, category: str | None = None) -> dict[str, dict[str, Any]]:
    return {c["anchor"]: c for c in env.data["conflicts"] if category in (None, c["category"])}


# ---- catalog and graph loading ---------------------------------------------------------------


async def test_catalog_has_the_four_pinned_tools_and_arguments(client):
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "trace_normative_refs", "detect_standard_conflicts", "compare_term_definitions", "get_conflict_subgraph",
    }
    arguments = {name: set(tool.input_schema["properties"]) for name, tool in tools.items()}
    assert arguments == {
        "trace_normative_refs": {"doc_id", "depth"},
        "detect_standard_conflicts": {"doc_ids"},
        "compare_term_definitions": {"term"},
        "get_conflict_subgraph": {"doc_ids", "depth"},
    }
    depth = tools["get_conflict_subgraph"].input_schema["properties"]["depth"]
    assert (depth["minimum"], depth["maximum"], depth["default"]) == (1, 2, 1)
    assert all(tool.annotations.read_only_hint for tool in tools.values())


def test_graph_loads_once_and_keeps_parallel_citations_distinct(runtime):
    graph = citation_graph(runtime)
    assert citation_graph(runtime) is graph
    counts = runtime.corpus.execute(
        "SELECT (SELECT count(*) FROM standards_nodes), (SELECT count(*) FROM citation_edges)"
    ).fetchone()
    assert (graph.document_count, graph.citation_count) == tuple(counts)
    editions = [c.cited_edition for c in graph.outbound("ITU-R M.2012") if c.target == "ITU-R M.2150"]
    assert sorted(editions) == ["M.2150-2", "M.2150-3"]


# ---- detect_standard_conflicts (REQ-FN-302) --------------------------------------------------


async def test_verified_superseded_references_are_critical_with_verbatim_evidence(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3102", "ITU-T Y.3151", "ITU-R M.2012"])
    assert env.error is None and env.truncated is False
    assert env.provenance.verification_status == "VERIFIED_EXACT"
    assert env.provenance.source_system == "ITU_STANDARDS_GRAPH" and env.provenance.cache_status == "LOCAL_CORPUS"

    superseded = conflicts(env, "SUPERSEDED_REFERENCE")
    expected = {
        "ITU-T Y.3102 -> ITU-T Y.3150 (2018)": "Y.3150 (09/20)",
        "ITU-T Y.3151 -> ITU-T Y.3150 (2018)": "Y.3150 (09/20)",
        "ITU-T Y.3151 -> ITU-T G.7702 (2018)": "G.7702 (04/22)",
        "ITU-R M.2012 -> ITU-R M.2150 (M.2150-2)": "M.2150-3 (02/2026)",
    }
    for anchor, in_force in expected.items():
        item = superseded[anchor]
        assert item["severity"] == "critical" and item["ref_type"] == "Normative"
        assert item["source"]["status"] == "In Force" and item["cited_edition_status"] == "Superseded"
        assert item["target"]["in_force_edition"] == in_force
        assert item["excerpt"] and item["source_section"] and item["source_page"]
        assert item["source"]["source_url"].startswith("https://www.itu.int/")
        assert anchor in env.provenance.exact_anchors
    assert len(superseded) >= 2  # SRS acceptance: at least two real SUPERSEDED_REFERENCE edges

    y3102 = superseded["ITU-T Y.3102 -> ITU-T Y.3150 (2018)"]
    assert y3102["excerpt"] == (
        "[ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network "
        "softwarization for IMT-2020."
    )
    assert (y3102["source_section"], y3102["source_page"]) == ("clause 2", "7")
    assert y3102["cited_edition_url"] == "https://www.itu.int/rec/T-REC-Y.3150-201801-S"


async def test_conflicts_are_sorted_by_severity_and_counted(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3102", "ITU-T Y.3151", "ITU-R M.2012"])
    items = env.data["conflicts"]
    ranks = [("critical", "warning", "info").index(item["severity"]) for item in items]
    assert ranks == sorted(ranks)
    summary = env.data["summary"]
    assert summary["conflicts"] == len(items) == env.total_available
    assert summary["by_severity"]["critical"] == 4
    assert sum(summary["by_category"].values()) == sum(summary["by_severity"].values()) == len(items)
    assert env.data["scope"]["seed_doc_ids"] == ["ITU-T Y.3102", "ITU-T Y.3151", "ITU-R M.2012"]
    assert "2026-12-29" in env.notices[0] and env.provenance.edition_or_fetched_utc == "2026-12-29"


async def test_superseded_edition_in_a_bibliography_is_a_warning(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3151"])
    item = conflicts(env)["ITU-T Y.3151 -> ITU-T G.7701 (2016)"]
    assert (item["category"], item["severity"], item["ref_type"]) == ("SUPERSEDED_REFERENCE", "warning", "Informative")
    assert "an informative reference" in item["explanation"]


async def test_year_that_matches_two_editions_is_resolved_by_title_and_not_flagged(client):
    """ITU-T Y.3150 cites "Y.3112 (2018)"; Y.3112 has a superseded 05/18 and an in-force 12/18 edition."""
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3150"])
    assert not [anchor for anchor in conflicts(env) if "ITU-T Y.3112" in anchor]
    trace = await call(client, "trace_normative_refs", doc_id="ITU-T Y.3150")
    cited = next(h for h in trace.data["outbound"] if h["anchor"] == "ITU-T Y.3150 -> ITU-T Y.3112 (2018)")
    assert cited["cited_edition_status"] == "In Force"


async def test_version_drift_inside_one_document(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-R M.2012"])
    drift = conflicts(env, "VERSION_DRIFT")["ITU-R M.2150"]
    assert drift["severity"] == "warning"
    assert [use["cited_edition"] for use in drift["editions_cited"]] == ["M.2150-2", "M.2150-3"]
    assert drift["most_cited_edition"] == "M.2150-3"  # a tie goes to the edition in force
    citing = {c["doc_id"] for use in drift["editions_cited"] for c in use["cited_by"]}
    assert citing == {"ITU-R M.2012"}


async def test_version_drift_with_an_unmatched_year_is_a_data_quality_note_not_a_superseded_reference(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3102", "ITU-T Y.3152"])
    drift = conflicts(env, "VERSION_DRIFT")["ITU-T Y.3100"]
    uses = {use["cited_edition"]: use for use in drift["editions_cited"]}
    assert set(uses) == {"2017", "2018"}
    assert uses["2018"]["cited_edition_status"] == "Unmatched"
    assert [c["doc_id"] for c in uses["2018"]["cited_by"]] == ["ITU-T Y.3152"]
    assert "ITU-T Y.3102" in {c["doc_id"] for c in uses["2017"]["cited_by"]}
    assert len(drift["data_quality_notes"]) == 1 and "2017, 2017 Cor.1" in drift["data_quality_notes"][0]
    assert "ITU-T Y.3152 -> ITU-T Y.3100 (2018)" not in conflicts(env, "SUPERSEDED_REFERENCE")


async def test_one_edition_written_two_ways_is_not_drift(client):
    """Eight ITU-T documents cite "ITU-R M.2083-0 (2015)"; Y.3150 writes "ITU-R M.2083 (2015)". Ingestion stores one label."""
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3100", "ITU-T Y.3112", "ITU-T Y.3150"])
    assert env.truncated is False
    assert "ITU-R M.2083" not in conflicts(env, "VERSION_DRIFT")
    trace = await call(client, "trace_normative_refs", doc_id="ITU-T Y.3150")
    m2083 = next(h for h in trace.data["outbound"] if h["doc_id"] == "ITU-R M.2083")
    assert (m2083["cited_edition"], m2083["cited_edition_status"]) == ("M.2083-0", "In Force")

    real_drift = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3101"])
    assert "ITU-T Y.3011" in conflicts(real_drift, "VERSION_DRIFT")  # 2012 against an unmatched 2011


async def test_many_conflicts_are_cut_to_the_payload_limit_most_severe_first(client, runtime):
    env = await call(client, "detect_standard_conflicts", doc_ids=TEN_SEEDS)
    assert serialized_size(env.model_dump(mode="json")) <= runtime.settings.max_payload_bytes - MARGIN
    assert env.truncated is True and len(env.data["conflicts"]) < env.total_available
    assert env.data["summary"]["conflicts"] == env.total_available == 13  # the summary counts all of them
    assert [c["severity"] for c in env.data["conflicts"][:3]] == ["critical"] * 3
    assert {c["anchor"] for c in env.data["conflicts"]} <= set(env.provenance.exact_anchors)
    assert not any(notice.startswith("Truncated `") for notice in env.notices)


async def test_document_without_conflicts_returns_an_empty_list_and_a_plain_statement(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3110"])
    assert env.data["conflicts"] == [] and env.total_available == 0
    assert env.data["summary"]["conflicts"] == 0
    assert env.data["message"].startswith("No SUPERSEDED_REFERENCE, VERSION_DRIFT or UNRESOLVED_REFERENCE was found")
    assert env.provenance.verification_status == "VERIFIED_EXACT"


async def test_real_corpus_has_no_unresolved_references(client):
    """Every normative target in the corpus is an ITU document with a verified status (build report)."""
    env = await call(client, "detect_standard_conflicts", doc_ids=TEN_SEEDS)
    assert env.data["summary"]["by_category"]["UNRESOLVED_REFERENCE"] == 0


async def test_reference_only_document_is_a_partial_match(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3011"])
    assert env.provenance.verification_status == "PARTIAL_MATCH"
    assert any("reference-only" in notice for notice in env.notices)


# ---- trace_normative_refs (REQ-FN-301) -------------------------------------------------------


async def test_trace_depth_one_lists_every_citation_of_the_document(client, runtime):
    env = await call(client, "trace_normative_refs", doc_id="ITU-T Y.3100")
    rows = runtime.corpus.execute(
        "SELECT count(*) FROM citation_edges WHERE source_doc_id = ?1 OR target_doc_id = ?1", ("ITU-T Y.3100",)
    ).fetchone()[0]
    assert env.total_available == rows == len(env.data["outbound"]) + len(env.data["inbound"]) == 22
    assert env.truncated is False and env.provenance.verification_status == "VERIFIED_EXACT"

    root = env.data["document"]
    assert (root["doc_id"], root["status"], root["edition"], root["ingested"]) == (
        "ITU-T Y.3100", "In Force", "Y.3100 (09/17)", True,
    )
    assert [e["edition"] for e in root["editions"]] == ["2017", "2017 Cor.1"]

    for direction in ("outbound", "inbound"):
        items = env.data[direction]
        assert [item["ref_type"] for item in items] == sorted((i["ref_type"] for i in items), reverse=True)  # Normative first
        for item in items:
            assert item["hop"] == 1 and item["via"] == "ITU-T Y.3100" and item["doc_id"] != "ITU-T Y.3100"
            assert item["status"] in STATUSES and item["anchor"] in env.provenance.exact_anchors
        assert env.data["counts"][direction]["returned"] == len(items)

    superseded = next(h for h in env.data["outbound"] if h["doc_id"] == "ITU-T Y.2012")
    assert (superseded["cited_edition"], superseded["cited_edition_status"], superseded["edition"]) == (
        "2006", "Superseded", "Y.2012 (04/10)",
    )
    assert any("informative" in notice for notice in env.notices)


@pytest.mark.parametrize(("depth", "citations"), [(1, 6), (2, 24)])
async def test_trace_follows_normative_citations_up_to_depth(client, depth, citations):
    env = await call(client, "trace_normative_refs", doc_id="ITU-T Y.3152", depth=depth)
    assert env.data["depth"] == depth and env.truncated is False and env.total_available == citations
    for direction in ("outbound", "inbound"):
        items = env.data[direction]
        assert all(item["doc_id"] != "ITU-T Y.3152" for item in items)
        assert all(item["ref_type"] == "Normative" for item in items if item["hop"] > 1)
        normative = [item for item in items if item["ref_type"] == "Normative"]
        assert [item["hop"] for item in normative] == sorted(item["hop"] for item in normative)
        distance: dict[str, int] = {}
        for item in normative:
            assert distance.setdefault(item["doc_id"], item["hop"]) == item["hop"]  # one distance per document
            expected_via = "ITU-T Y.3152" if item["hop"] == 1 else item["via"]
            assert item["via"] == expected_via and (item["hop"] == 1 or distance[item["via"]] == item["hop"] - 1)
    hops = {item["hop"] for item in env.data["outbound"] + env.data["inbound"]}
    assert hops == set(range(1, depth + 1))


async def test_trace_ends_at_the_citation_cycles_of_the_corpus(client):
    """ITU-R M.2070 and M.1036 cite each other normatively. The walk must not come back to its root."""
    totals = []
    for depth in (1, 2, 3):
        env = await call(client, "trace_normative_refs", doc_id="ITU-R M.2070", depth=depth)
        assert env.truncated is False
        items = env.data["outbound"] + env.data["inbound"]
        assert all(item["doc_id"] != "ITU-R M.2070" for item in items)
        totals.append(env.total_available)
    assert totals == [12, 23, 23]  # hop 3 adds nothing: the only parsed document at hop 2 leads back to the root
    normative = [i for i in env.data["outbound"] if i["ref_type"] == "Normative"]
    assert {"ITU-R M.1036"} == {i["doc_id"] for i in normative if i["hop"] == 1 and i["ingested"]}
    assert {"ITU-R M.1036"} == {i["via"] for i in env.data["outbound"] if i["hop"] == 2}


async def test_large_trace_is_cut_to_the_payload_limit_with_the_normative_chain_first(client, runtime):
    env = await call(client, "trace_normative_refs", doc_id="ITU-T Y.3150", depth=3)
    limit = runtime.settings.max_payload_bytes
    assert serialized_size(env.model_dump(mode="json")) <= limit - MARGIN
    assert env.truncated is True
    returned = env.data["outbound"] + env.data["inbound"]
    assert len(returned) < env.total_available
    assert sum(env.data["counts"][d]["citations"] for d in ("outbound", "inbound")) == env.total_available
    assert all(item["ref_type"] == "Normative" for item in returned)
    assert not any(notice.startswith("Truncated `") for notice in env.notices)  # cut by the suite, not by governance
    assert {item["anchor"] for item in returned} <= set(env.provenance.exact_anchors)


@pytest.mark.parametrize(
    ("written", "registry_id"),
    [
        ("Y.3100", "ITU-T Y.3100"),
        ("itu-t y.3100", "ITU-T Y.3100"),
        ("Rec. ITU-T Y.3100", "ITU-T Y.3100"),
        ("Recommendation ITU-T Y.3100 (09/17)", "ITU-T Y.3100"),
        ("  ITU-T   Y.3100  ", "ITU-T Y.3100"),
        ("M.2083-0", "ITU-R M.2083"),
        ("ITU-R M.2083", "ITU-R M.2083"),
        ("Recommendation ITU-R M.2083-0 (2015)", "ITU-R M.2083"),
        ("Report ITU-R M.2410", "ITU-R Report M.2410"),
        ("ITU-R Report M.2410-0", "ITU-R Report M.2410"),
        ("ITU-T P.10/G.100", "ITU-T P.10"),
        ("3gpp ts 22.261", "3GPP TS 22.261"),
    ],
)
async def test_document_identifiers_are_accepted_in_loose_forms(client, written, registry_id):
    env = await call(client, "trace_normative_refs", doc_id=written)
    assert env.error is None and env.data["document"]["doc_id"] == registry_id
    assert env.provenance.document_or_endpoint == registry_id and registry_id in env.provenance.exact_anchors


async def test_bare_number_of_a_report_is_resolved_and_the_assumption_is_stated(client):
    env = await call(client, "trace_normative_refs", doc_id="M.2410")
    assert env.data["document"]["doc_id"] == "ITU-R Report M.2410" and env.data["document"]["kind"] == "report"
    assert any("was read as ITU-R Report M.2410" in notice for notice in env.notices)
    assert env.provenance.verification_status == "PARTIAL_MATCH"  # reference-only: its own references are unknown
    assert env.data["outbound"] == [] and len(env.data["inbound"]) == 3


async def test_wrong_kind_or_sector_is_not_guessed(client):
    env = await call(client, "trace_normative_refs", doc_id="Report ITU-R M.2083")
    assert env.provenance.verification_status == "NOT_FOUND"
    assert env.data["unresolved_doc_ids"] == [{"input": "Report ITU-R M.2083", "suggestions": ["ITU-R M.2083"]}]
    env = await call(client, "trace_normative_refs", doc_id="ITU-R Y.3100")
    assert env.data["unresolved_doc_ids"][0]["suggestions"] == ["ITU-T Y.3100"]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("trace_normative_refs", {"doc_id": "ITU-T X.9999"}),
        ("detect_standard_conflicts", {"doc_ids": ["ITU-T X.9999", "not a standard"]}),
        ("get_conflict_subgraph", {"doc_ids": ["ITU-T X.9999"], "depth": 2}),
    ],
)
async def test_unknown_document_is_not_found_with_the_corpus_boundary(client, runtime, tool, arguments):
    result = await client.call_tool(tool, arguments)
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is False and env.error is None
    assert env.provenance.verification_status == "NOT_FOUND" and env.provenance.exact_anchors == []
    assert env.total_available == 0
    assert env.data["unresolved_doc_ids"][0]["input"] == "ITU-T X.9999"
    assert env.data["message"].startswith("No document in the registry matches 'ITU-T X.9999'")
    boundary = env.data["corpus_boundary"]
    ingested = [r[0] for r in runtime.corpus.execute("SELECT doc_id FROM standards_nodes WHERE ingested = 1 ORDER BY doc_id")]
    assert boundary["ingested_recommendations"] == ingested and len(ingested) == 20
    assert boundary["status_checked_utc"] == "2026-12-29"
    for records in ("outbound", "inbound", "conflicts", "nodes", "edges"):
        assert not env.data.get(records)


async def test_known_and_unknown_documents_together_are_a_partial_match(client):
    env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3100", "ITU-T X.9999", "y.3100"])
    assert env.provenance.verification_status == "PARTIAL_MATCH"
    assert env.data["scope"]["seed_doc_ids"] == ["ITU-T Y.3100"]  # the duplicate is merged
    assert [u["input"] for u in env.data["unresolved_doc_ids"]] == ["ITU-T X.9999"]
    assert "ITU-T Y.3100 -> ITU-T Y.2012 (2006)" in conflicts(env, "SUPERSEDED_REFERENCE")
    assert any("'ITU-T X.9999'" in notice for notice in env.notices)

    clean = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T Y.3110", "ITU-T X.9999"])
    assert clean.data["conflicts"] == [] and clean.data["message"].startswith("No SUPERSEDED_REFERENCE")
    assert clean.provenance.verification_status == "PARTIAL_MATCH"


@pytest.mark.parametrize(
    ("tool", "arguments", "field"),
    [
        ("trace_normative_refs", {"doc_id": "Y.3100", "depth": 4}, "depth"),
        ("trace_normative_refs", {"doc_id": ""}, "doc_id"),
        ("detect_standard_conflicts", {"doc_ids": []}, "doc_ids"),
        ("detect_standard_conflicts", {"doc_ids": ["Y.3100"] * 11}, "doc_ids"),
        ("get_conflict_subgraph", {"doc_ids": ["Y.3100"], "depth": 3}, "depth"),
        ("compare_term_definitions", {"term": "x"}, "term"),
        ("get_conflict_subgraph", {"doc_ids": ["Y.3100"], "url": "https://example.org"}, "url"),
    ],
)
async def test_invalid_arguments_are_rejected_with_a_structured_error(client, tool, arguments, field):
    result = await client.call_tool(tool, arguments)
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.data is None
    assert env.error.code == "VALIDATION_ERROR"
    assert field in {detail["field"].split(".")[0] for detail in env.error.details}


# ---- compare_term_definitions (REQ-FN-303) ---------------------------------------------------


def definitions_of(env: Envelope) -> list[dict[str, Any]]:
    return [{**d, "definition_text": v["definition_text"]} for v in env.data["variants"] for d in v["definitions"]]


async def test_imt_2020_definitions_diverge_across_ten_documents(client, runtime):
    env = await call(client, "compare_term_definitions", term="IMT-2020")
    stored = runtime.corpus.execute(
        "SELECT doc_id, clause_ref, definition_text FROM term_definitions WHERE term_normalized = 'imt-2020'"
    ).fetchall()
    returned = {(d["doc_id"], d["clause_ref"], d["definition_text"]) for d in definitions_of(env)}
    assert returned == {tuple(row) for row in stored}  # every definition, verbatim
    assert (env.data["documents"], env.data["distinct_texts"], env.total_available) == (10, 6, 10)
    assert env.data["divergence"] == "substantive" and env.provenance.verification_status == "VERIFIED_EXACT"

    reference, *others = env.data["variants"]
    assert reference["is_reference"] and reference["documents"] == 3 and reference["diff"] == []
    assert "related technologies that provide" in reference["definition_text"]
    assert {v["divergence"] for v in others} == {"editorial", "substantive"}
    y3130 = next(v for v in others if v["definitions"][0]["doc_id"] == "ITU-T Y.3130")
    assert y3130["divergence"] == "substantive" and y3130["similarity"] < 0.9
    assert {"op": "replace", "reference": "technologies", "variant": "aspects"} in y3130["diff"]

    anchors = {d["anchor"] for d in definitions_of(env)}
    assert "ITU-T Y.3100 §3.2.6" in anchors and anchors <= set(env.provenance.exact_anchors)
    assert "https://www.itu.int/rec/T-REC-Y.3100" in env.provenance.exact_anchors


async def test_user_plane_has_two_unrelated_definitions_from_two_sources(client):
    env = await call(client, "compare_term_definitions", term="user plane")
    assert (env.data["documents"], env.data["distinct_texts"]) == (5, 3)
    assert env.data["attributed_sources"] == ["ITU-T Y.1714", "ITU-T Y.2011"]
    by_text = {v["definition_text"]: v for v in env.data["variants"]}
    reference = by_text["Refers to the set of traffic forwarding components through which traffic flows."]
    assert reference["is_reference"] and reference["divergence"] == "identical"
    synonym = by_text["A synonym for data plane."]
    assert synonym["divergence"] == "substantive" and synonym["similarity"] == 0.0
    assert {d["doc_id"] for d in synonym["definitions"]} == {"ITU-T Y.3102", "ITU-T Y.3104"}
    assert {d["defined_in"] for d in synonym["definitions"]} == {"ITU-T Y.2011"}
    reworded = by_text["This refers to the set of traffic forwarding components through which traffic flows."]
    assert reworded["divergence"] == "editorial"
    assert reworded["diff"] == [{"op": "replace", "reference": "Refers", "variant": "This refers"}]


async def test_quality_of_experience_differs_substantively_between_two_documents(client):
    env = await call(client, "compare_term_definitions", term="quality of experience")
    assert (env.data["documents"], env.data["distinct_texts"], env.data["divergence"]) == (2, 2, "substantive")
    assert env.data["attributed_sources"] == ["ITU-T P.10"]  # both attribute their text to the same source
    assert [v["definitions"][0]["anchor"] for v in env.data["variants"]] == ["ITU-T Y.3106 §3.1.4", "ITU-T Y.3107 §3.1.9"]


async def test_identical_and_editorial_terms_are_not_called_substantive(client):
    same = await call(client, "compare_term_definitions", term="network slice")
    assert (same.data["documents"], same.data["distinct_texts"], same.data["divergence"]) == (12, 1, "identical")
    swapped = await call(client, "compare_term_definitions", term="virtual resource")  # "may be not" / "may not be"
    assert swapped.data["divergence"] == "editorial"


@pytest.mark.parametrize(
    ("written", "term"),
    [
        ("imt 2020", "imt-2020"),
        ("  User   Planes ", "user plane"),
        ("Software defined networking", "software-defined networking"),
        ("fixed-mobile convergence", "fixed mobile convergence"),
        ("QoE", "quality of experience"),
        ("quality of experience (QoE)", "quality of experience"),
    ],
)
async def test_terms_are_matched_across_case_hyphens_spacing_plurals_and_abbreviations(client, written, term):
    env = await call(client, "compare_term_definitions", term=written)
    assert env.data["term_normalized"] == term and env.data["match"] == "exact"
    assert env.provenance.verification_status == "VERIFIED_EXACT"


async def test_substring_matches_are_partial(client):
    one = await call(client, "compare_term_definitions", term="softwarization")
    assert one.provenance.verification_status == "PARTIAL_MATCH"
    assert (one.data["term_normalized"], one.data["match"]) == ("network softwarization", "partial")
    assert one.data["variants"]

    several = await call(client, "compare_term_definitions", term="service")
    assert several.provenance.verification_status == "PARTIAL_MATCH"
    assert [c["term"] for c in several.data["candidate_terms"]] == [
        "quality of service", "service continuity", "service instance", "service level agreement",
    ]
    assert "variants" not in several.data and several.provenance.exact_anchors == []


async def test_unknown_term_is_not_found_and_lists_what_is_available(client, runtime):
    env = await call(client, "compare_term_definitions", term="network slicing")  # not defined in the corpus
    assert env.error is None and env.provenance.verification_status == "NOT_FOUND"
    assert "variants" not in env.data and env.provenance.exact_anchors == []
    assert env.data["closest_terms"][0] == "network slice"
    terms = [r[0] for r in runtime.corpus.execute("SELECT DISTINCT term_normalized FROM term_definitions ORDER BY 1")]
    assert env.data["available_terms"] == terms and env.data["available_terms_total"] == len(terms) == 45
    assert env.data["corpus_boundary"]["status_checked_utc"] == "2026-12-29"


# ---- get_conflict_subgraph (REQ-FN-304) ------------------------------------------------------


def assert_graph_contract(data: dict[str, Any]) -> None:
    assert {"nodes", "edges", "seed_doc_ids", "depth", "summary"} <= set(data)
    assert set(data["summary"]) == SUMMARY_KEYS
    node_ids = [node["id"] for node in data["nodes"]]
    assert len(node_ids) == len(set(node_ids))
    for node in data["nodes"]:
        assert set(node) == NODE_KEYS
        assert node["sector"] in {"ITU-T", "ITU-R", "ITU-D", "External"}
        assert node["kind"] in {"recommendation", "report", "external"}
        assert node["status"] in STATUSES and len(node["title"]) <= 80
        assert isinstance(node["ingested"], bool) and isinstance(node["is_seed"], bool)
    for edge in data["edges"]:
        assert set(edge) == EDGE_KEYS
        assert edge["source"] in node_ids and edge["target"] in node_ids  # no edge without both end nodes
        assert edge["id"].startswith("e") and edge["id"][1:].isdigit()
        assert edge["ref_type"] in {"Normative", "Informative"}
        assert edge["conflict"] in {None, "SUPERSEDED_REFERENCE", "VERSION_DRIFT", "UNRESOLVED_REFERENCE"}
        assert edge["severity"] in {"critical", "warning", "info", "none"}
        assert (edge["conflict"] is None) == (edge["severity"] == "none")
        assert edge["excerpt"] is None or len(edge["excerpt"]) <= 160
    summary = data["summary"]
    assert (summary["nodes"], summary["edges"]) == (len(data["nodes"]), len(data["edges"]))
    for key, category in (
        ("superseded_references", "SUPERSEDED_REFERENCE"),
        ("version_drifts", "VERSION_DRIFT"),
        ("unresolved_references", "UNRESOLVED_REFERENCE"),
    ):
        assert summary[key] == sum(edge["conflict"] == category for edge in data["edges"])
    for node in data["nodes"]:
        touching = [e for e in data["edges"] if e["conflict"] and node["id"] in (e["source"], e["target"])]
        assert node["conflict_count"] == len(touching)
    linked = set(data["seed_doc_ids"])  # every document is joined to a seed by the returned edges
    for _ in data["nodes"]:
        linked |= {end for e in data["edges"] if {e["source"], e["target"]} & linked for end in (e["source"], e["target"])}
    assert linked == set(node_ids)


async def test_small_subgraph_is_complete_and_matches_the_contract(client, runtime):
    env = await call(client, "get_conflict_subgraph", doc_ids=["Y.3152"])
    data = env.data
    assert set(data) == {"nodes", "edges", "seed_doc_ids", "depth", "summary"}  # exactly the contract
    assert_graph_contract(data)
    assert data["seed_doc_ids"] == ["ITU-T Y.3152"] and data["depth"] == 1
    assert (data["summary"]["omitted_nodes"], data["summary"]["omitted_edges"]) == (0, 0)
    assert env.truncated is False and env.total_available == len(data["nodes"]) + len(data["edges"])

    seed = data["nodes"][0]
    assert seed == {
        "id": "ITU-T Y.3152", "label": "Y.3152", "sector": "ITU-T", "kind": "recommendation",
        "title": "Advanced data plane programmability for IMT-2020", "status": "In Force", "edition": "Y.3152 (04/19)",
        "ingested": True, "is_seed": True, "source_url": "https://www.itu.int/rec/T-REC-Y.3152",
        "conflict_count": seed["conflict_count"],
    }
    edges = {edge["anchor"]: edge for edge in data["edges"]}
    superseded = edges["ITU-T Y.3152 -> ITU-T Y.3150 (2018)"]
    assert (superseded["conflict"], superseded["severity"], superseded["cited_edition_status"]) == (
        "SUPERSEDED_REFERENCE", "critical", "Superseded",
    )
    row = runtime.corpus.execute(
        "SELECT id FROM citation_edges WHERE source_doc_id = 'ITU-T Y.3152' AND target_doc_id = 'ITU-T Y.3150'"
    ).fetchone()
    assert superseded["id"] == f"e{row[0]}"
    drifting = edges["ITU-T Y.3152 -> ITU-T Y.3100 (2018)"]
    assert (drifting["conflict"], drifting["severity"], drifting["cited_edition_status"]) == (
        "VERSION_DRIFT", "warning", "Unmatched",
    )
    assert all(edge["excerpt"] for edge in data["edges"])  # nothing had to be dropped
    assert superseded["anchor"] in env.provenance.exact_anchors and "ITU-T Y.3150" in env.provenance.exact_anchors


async def test_ten_seed_depth_two_subgraph_fits_the_payload_limit_and_stays_consistent(client, runtime):
    env = await call(client, "get_conflict_subgraph", doc_ids=TEN_SEEDS, depth=2)
    limit = runtime.settings.max_payload_bytes
    assert serialized_size(env.model_dump(mode="json")) <= limit - MARGIN
    assert not any(notice.startswith("Truncated `") for notice in env.notices)  # governance did not have to cut
    data = env.data
    assert_graph_contract(data)
    assert data["seed_doc_ids"] == TEN_SEEDS and data["depth"] == 2
    assert [node["id"] for node in data["nodes"][:10]] == TEN_SEEDS and all(n["is_seed"] for n in data["nodes"][:10])

    summary = data["summary"]
    assert summary["omitted_nodes"] > 0 and summary["omitted_edges"] > 0 and env.truncated is True
    assert env.total_available == sum(summary[k] for k in ("nodes", "edges", "omitted_nodes", "omitted_edges"))
    assert any(str(summary["omitted_edges"]) in notice and "left out" in notice for notice in env.notices)

    labels = [edge["conflict"] is not None for edge in data["edges"]]
    assert labels == sorted(labels, reverse=True)  # conflict edges are kept before the others
    severities = [("critical", "warning", "info").index(e["severity"]) for e in data["edges"] if e["conflict"]]
    assert severities == sorted(severities)


async def test_subgraph_reaches_inbound_and_outbound_neighbours(client):
    env = await call(client, "get_conflict_subgraph", doc_ids=["ITU-T Y.3110"])
    assert_graph_contract(env.data)
    sources = {edge["source"] for edge in env.data["edges"]}
    targets = {edge["target"] for edge in env.data["edges"]}
    assert "ITU-T Y.3110" in sources and "ITU-T Y.3110" in targets
    assert all(not node["is_seed"] for node in env.data["nodes"][1:])


# ---- performance (REQ-PF-001) ----------------------------------------------------------------


async def test_local_tools_answer_well_under_150_ms_at_p95(client):
    requests = [
        ("trace_normative_refs", {"doc_id": "ITU-T Y.3150", "depth": 3}),
        ("detect_standard_conflicts", {"doc_ids": TEN_SEEDS}),
        ("compare_term_definitions", {"term": "IMT-2020"}),
        ("get_conflict_subgraph", {"doc_ids": TEN_SEEDS, "depth": 2}),
    ]
    for tool, arguments in requests:
        latencies = []
        for _ in range(40):
            started = time.perf_counter()
            result = await client.call_tool(tool, arguments)
            latencies.append((time.perf_counter() - started) * 1000)
            assert result.is_error is False
        p95 = sorted(latencies)[int(len(latencies) * 0.95) - 1]
        assert p95 <= 150, f"{tool}: p95 {p95:.1f} ms"


# ---- corpus access ---------------------------------------------------------------------------


async def test_suite_never_writes_to_the_corpus(client, runtime):
    await call(client, "get_conflict_subgraph", doc_ids=["Y.3100"], depth=2)
    with pytest.raises(sqlite3.OperationalError):
        runtime.corpus.execute("DELETE FROM citation_edges")
