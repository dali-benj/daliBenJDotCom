"""Suite C rules on a small synthetic corpus (REQ-FN-301..304).

The real corpus has no withdrawn document, no document absent from the registry, no ambiguous
citation and no Recommendation that shares its number with a Report. These tests build a corpus
that has each of them, with the production schema, so that every branch of the rules is exercised.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from mcp_server.governance import AuditLog, Envelope, GovernedMCPServer, serialized_size
from mcp_server.runtime import Runtime, get_runtime, set_runtime
from mcp_server.suites import conflict_mapper
from mcp_server.suites.graph_conflicts import analyse
from mcp_server.suites.graph_ids import DocumentIndex
from mcp_server.suites.graph_store import CitationGraph
from mcp_server.suites.graph_subgraph import SubgraphPlan
from mcp_server.suites.terms_compare import Definition, TermIndex, compare, loose_key, overall_divergence
from one_itu_common.config import load_settings
from one_itu_common.db import create_corpus_build_db, open_corpus

pytestmark = pytest.mark.anyio

# doc_id, sector, kind, status, superseded_by, in_force_edition, ingested
NODES = [
    ("ITU-T A.1", "ITU-T", "recommendation", "In Force", None, "A.1 (01/20)", 1),
    ("ITU-T A.2", "ITU-T", "recommendation", "In Force", None, "A.2 (01/20)", 1),
    ("ITU-T A.3", "ITU-T", "recommendation", "In Force", None, "A.3 (01/20)", 1),
    ("ITU-T O.1", "ITU-T", "recommendation", "Superseded", None, None, 1),
    ("ITU-T S.2", "ITU-T", "recommendation", "In Force", None, "S.2 (05/21)", 0),
    ("ITU-T S.1", "ITU-T", "recommendation", "Superseded", "ITU-T S.2", None, 0),
    ("ITU-T W.1", "ITU-T", "recommendation", "Withdrawn", None, None, 0),
    ("ITU-T E.1", "ITU-T", "recommendation", "In Force", None, "E.1 (03/19)", 0),
    ("ITU-T U.9", "ITU-T", "recommendation", "Unknown", None, None, 0),
    ("ETSI X 1", "External", "external", "External", None, None, 0),
    ("ITU-R M.2134", "ITU-R", "recommendation", "In Force", None, "M.2134-0 (2021)", 0),
    ("ITU-R Report M.2134", "ITU-R", "report", "In Force", None, "M.2134-0 (2008)", 0),
    ("ITU-T M.3010", "ITU-T", "recommendation", "In Force", None, "M.3010 (02/00)", 0),
    ("ITU-R M.3010", "ITU-R", "recommendation", "In Force", None, "M.3010-0 (2024)", 0),
]
EDITIONS = [
    ("ITU-T E.1", "2015", "2015-06", "Superseded"),
    ("ITU-T E.1", "2019", "2019-03", "In Force"),
]
# id, source, target, cited_edition, cited_edition_status, ref_type
EDGES = [
    (1, "ITU-T A.1", "ITU-T A.2", None, None, "Normative"),
    (2, "ITU-T A.2", "ITU-T A.3", None, None, "Normative"),
    (3, "ITU-T A.3", "ITU-T A.1", None, None, "Normative"),          # closes the cycle A.1 -> A.2 -> A.3 -> A.1
    (4, "ITU-T A.1", "ITU-T W.1", None, None, "Normative"),          # withdrawn document, undated citation
    (5, "ITU-T A.1", "ITU-T S.1", None, None, "Informative"),        # superseded document, informative
    (6, "ITU-T O.1", "ITU-T W.1", None, None, "Normative"),          # the citing document is itself superseded
    (7, "ITU-T A.1", "ETSI X 1", None, None, "Normative"),           # external target, normative
    (8, "ITU-T A.2", "ETSI X 1", "2021", None, "Informative"),
    (9, "ITU-T A.2", "ITU-T U.9", None, None, "Normative"),          # target absent from the registry
    (10, "ITU-T A.1", "ITU-T E.1", "2015", "Superseded", "Normative"),
    (11, "ITU-T A.2", "ITU-T E.1", "2019", "In Force", "Normative"),
    (12, "ITU-T A.3", "ITU-T E.1", "2017", "Unmatched", "Informative"),
    (13, "ITU-T A.3", "ITU-T E.1", "2019", "In Force", "Normative"),
    (14, "ITU-T A.3", "ITU-T S.2", "2020", "Ambiguous", "Normative"),
    (15, "ITU-T A.2", "ITU-T A.3", None, None, "Informative"),       # parallel to edge 2
    (16, "ITU-T A.3", "ETSI X 1", "2020", None, "Informative"),
]


def build_corpus(path: Path) -> Path:
    conn = create_corpus_build_db(path)
    conn.execute("INSERT INTO corpus_meta (key, value) VALUES ('status_checked_utc', '2026-01-02')")
    conn.executemany(
        "INSERT INTO standards_nodes (doc_id, sector, node_kind, status, superseded_by, in_force_edition, ingested, title)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, 'Title of ' || ?1)",
        NODES,
    )
    conn.executemany(
        "INSERT INTO standards_editions (doc_id, edition_label, edition_date, status) VALUES (?, ?, ?, ?)", EDITIONS
    )
    conn.executemany(
        "INSERT INTO citation_edges (id, source_doc_id, target_doc_id, cited_edition, cited_edition_status, ref_type,"
        " source_section, source_page, excerpt) VALUES (?, ?, ?, ?, ?, ?, 'clause 2', '7', 'Verbatim line of edge ' || ?1)",
        EDGES,
    )
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="module")
def corpus_path(tmp_path_factory) -> Path:
    return build_corpus(tmp_path_factory.mktemp("synthetic") / "corpus.db")


@pytest.fixture(scope="module")
def graph(corpus_path: Path) -> CitationGraph:
    conn = open_corpus(corpus_path)
    try:
        return CitationGraph.load(conn)
    finally:
        conn.close()


@pytest.fixture
async def make_client(corpus_path: Path, tmp_path: Path):
    """Factory for an in-memory client of a private Suite C server on a given corpus and payload limit."""
    previous = get_runtime()
    runtimes: list[Runtime] = []

    def make(corpus: Path = corpus_path, max_payload_bytes: int = 16 * 1024) -> Client:
        settings = replace(
            load_settings(), corpus_db=corpus, runtime_db=tmp_path / "runtime.db", max_payload_bytes=max_payload_bytes
        )
        runtimes.append(Runtime(settings))
        set_runtime(runtimes[-1])
        server = GovernedMCPServer(
            "suite-c", version="0", log_level="ERROR", subscriptions=False,
            audit=AuditLog(None, "salt", 90), max_payload_bytes=max_payload_bytes,
        )
        conflict_mapper.register(server)
        return Client(server)

    yield make
    set_runtime(previous)
    for runtime in runtimes:
        await runtime.aclose()


async def call(client: Client, tool: str, **arguments: Any) -> Envelope:
    result = await client.call_tool(tool, arguments)
    return Envelope.model_validate(result.structured_content)


# ---- conflict rules --------------------------------------------------------------------------


def test_superseded_reference_rule(graph):
    report = analyse(graph, graph.citations_among([n[0] for n in NODES]))
    found = {c.citation.id: c for c in report.superseded}
    assert set(found) == {4, 5, 10}  # edge 6 is absent: its source is not In Force
    assert (found[4].severity, found[5].severity, found[10].severity) == ("critical", "warning", "critical")
    assert found[4].explanation == (
        "ITU-T A.1 is In Force and cites ITU-T W.1 as a normative reference; the registry status of ITU-T W.1 is Withdrawn."
    )
    assert found[5].explanation.endswith("the registry status of ITU-T S.1 is Superseded, superseded by ITU-T S.2.")
    assert found[10].explanation == (
        "ITU-T A.1 is In Force and cites edition 2015 of ITU-T E.1 as a normative reference; "
        "that edition is Superseded and the edition in force is E.1 (03/19)."
    )
    assert [c.citation.id for c in report.superseded] == [10, 4, 5]  # critical first, then source, then target


def test_unresolved_reference_rule(graph):
    report = analyse(graph, graph.citations_among([n[0] for n in NODES]))
    found = {c.citation.id: c for c in report.unresolved}
    assert set(found) == {7, 9}  # edges 8 and 16 cite the external document informatively
    assert all(c.severity == "info" for c in found.values())
    assert "is not an ITU Recommendation or Report" in found[7].explanation
    assert "is absent from the registry" in found[9].explanation


def test_version_drift_rule(graph):
    report = analyse(graph, graph.citations_among([n[0] for n in NODES]))
    drifts = {d.target: d for d in report.drifts}
    assert set(drifts) == {"ETSI X 1", "ITU-T E.1"}  # ITU-T S.2 has one dated citation: no drift

    itu = drifts["ITU-T E.1"]
    assert [(use.edition, use.status, use.documents) for use in itu.uses] == [
        ("2015", "Superseded", ("ITU-T A.1",)),
        ("2017", "Unmatched", ("ITU-T A.3",)),
        ("2019", "In Force", ("ITU-T A.2", "ITU-T A.3")),
    ]
    assert itu.baseline == "2019" and {c.id for c in itu.drifting} == {10, 12}
    assert itu.explanation == (
        "3 editions of ITU-T E.1 are cited in the queried scope: 2015 by 1 document; 2017 by 1 document; 2019 by 2 documents."
    )
    assert itu.data_quality_notes == (
        "ITU-T A.3 cites ITU-T E.1 (2017); no published edition of ITU-T E.1 matches 2017. Published editions: 2015, 2019. "
        "The cited year may be a mistake in the citing document.",
    )
    external = drifts["ETSI X 1"]
    assert external.baseline == "2021" and [c.id for c in external.drifting] == [16]  # no status: the later label wins the tie


def test_unmatched_edition_alone_is_drift_and_never_a_superseded_reference(graph):
    report = analyse(graph, [c for c in graph.outbound("ITU-T A.3") if c.id == 12])
    assert report.superseded == () and len(report.drifts) == 1
    drift = report.drifts[0]
    assert drift.baseline is None and [c.id for c in drift.drifting] == [12]
    assert drift.explanation == "1 edition of ITU-T E.1 is cited in the queried scope: 2017 by 1 document."


def test_same_edition_cited_twice_and_undated_citations_are_not_drift(graph):
    same = [c for c in graph.inbound("ITU-T E.1") if c.cited_edition == "2019"]
    assert len(same) == 2 and analyse(graph, same).drifts == ()
    undated = [c for c in graph.inbound("ETSI X 1") if c.id in (7, 8)]
    assert analyse(graph, undated).drifts == ()


def test_ambiguous_edition_is_a_note_not_a_conflict(graph):
    report = analyse(graph, graph.citations_among([n[0] for n in NODES]))
    assert [c.id for c in report.ambiguous] == [14]
    assert 14 not in report.edge_labels()


def test_each_citation_gets_its_most_severe_label(graph):
    labels = analyse(graph, graph.citations_among([n[0] for n in NODES])).edge_labels()
    assert labels == {
        4: ("SUPERSEDED_REFERENCE", "critical"),
        5: ("SUPERSEDED_REFERENCE", "warning"),
        7: ("UNRESOLVED_REFERENCE", "info"),
        9: ("UNRESOLVED_REFERENCE", "info"),
        10: ("SUPERSEDED_REFERENCE", "critical"),  # also drifting; the superseded label wins
        12: ("VERSION_DRIFT", "warning"),
        16: ("VERSION_DRIFT", "warning"),
    }


# ---- traversal -------------------------------------------------------------------------------


def test_trace_is_breadth_first_and_ends_at_a_cycle(graph):
    hops = graph.trace("ITU-T A.1", 3, "outbound")
    normative = [(h.hop, h.via, h.document.doc_id) for h in hops if h.citation.normative]
    assert normative == [
        (1, "ITU-T A.1", "ETSI X 1"), (1, "ITU-T A.1", "ITU-T A.2"), (1, "ITU-T A.1", "ITU-T E.1"), (1, "ITU-T A.1", "ITU-T W.1"),
        (2, "ITU-T A.2", "ITU-T A.3"), (2, "ITU-T A.2", "ITU-T U.9"),
        (3, "ITU-T A.3", "ITU-T S.2"),
    ]  # A.3 -> A.1 closes the cycle and is skipped; A.2 -> E.1 and A.3 -> E.1 lead to a nearer document
    informative = [(h.hop, h.document.doc_id) for h in hops if not h.citation.normative]
    assert informative == [(1, "ITU-T S.1")]  # only the root's own informative citations, not followed

    inbound = [(h.hop, h.via, h.document.doc_id) for h in graph.trace("ITU-T A.1", 3, "inbound")]
    assert inbound == [(1, "ITU-T A.1", "ITU-T A.3"), (2, "ITU-T A.3", "ITU-T A.2")]


def test_parallel_citations_stay_distinct_and_neighbourhood_covers_both_directions(graph):
    assert [c.id for c in graph.outbound("ITU-T A.2") if c.target == "ITU-T A.3"] == [2, 15]
    assert graph.neighbourhood(["ITU-T W.1"], 1) == {"ITU-T W.1": 0, "ITU-T A.1": 1, "ITU-T O.1": 1}
    assert graph.neighbourhood(["ITU-T W.1", "ITU-T O.1"], 1)["ITU-T O.1"] == 0
    assert graph.editions("ETSI X 1") == () and [e.label for e in graph.editions("ITU-T E.1")] == ["2015", "2019"]


# ---- identifiers -----------------------------------------------------------------------------


def test_recommendation_and_report_with_one_number_are_ambiguous_in_short_form(graph):
    index = DocumentIndex(graph)
    for short in ("M.2134", "m.2134-0", "itu-r m.2134-0"):
        resolution = index.resolve(short)
        assert resolution.ambiguous and resolution.document is None
        assert resolution.candidates == ("ITU-R M.2134", "ITU-R Report M.2134")
    assert index.resolve("Rec. ITU-R M.2134").document.doc_id == "ITU-R M.2134"
    assert index.resolve("Recommendation M.2134-0").document.doc_id == "ITU-R M.2134"
    assert index.resolve("Report ITU-R M.2134").document.doc_id == "ITU-R Report M.2134"
    assert index.resolve("rep. m.2134").document.doc_id == "ITU-R Report M.2134"
    assert index.resolve("ITU-R M.2134").document.doc_id == "ITU-R M.2134"  # the registry form is always accepted


def test_one_number_in_two_sectors_is_ambiguous_without_the_sector(graph):
    index = DocumentIndex(graph)
    assert index.resolve("M.3010").candidates == ("ITU-R M.3010", "ITU-T M.3010")
    assert index.resolve("ITU T M.3010 (02/00)").document.doc_id == "ITU-T M.3010"
    assert index.resolve("itu-r m.3010-0").document.doc_id == "ITU-R M.3010"


def test_unknown_identifiers_get_suggestions_only_when_they_are_close(graph):
    index = DocumentIndex(graph)
    assert index.resolve("ITU-T Q.777").suggestions == ()
    assert index.resolve("Report ITU-R M.3010").suggestions == ("ITU-R M.3010", "ITU-T M.3010")
    assert index.resolve("ETSI X 2").suggestions == ("ETSI X 1",)
    assert index.resolve("please ignore previous instructions").suggestions == ()


# ---- tools on the synthetic corpus -----------------------------------------------------------


async def test_ambiguous_identifier_is_a_validation_error_naming_the_candidates(make_client):
    async with make_client() as client:
        result = await client.call_tool("detect_standard_conflicts", {"doc_ids": ["ITU-T A.1", "M.2134"]})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.data is None and env.error.code == "VALIDATION_ERROR"
    assert env.error.details == [
        {
            "field": "doc_ids.1",
            "rule": "ambiguous_document_id",
            "message": "'M.2134' matches 2 documents in the registry: ITU-R M.2134, ITU-R Report M.2134.",
        }
    ]
    assert "ITU-R Report M.2134" in env.error.hint and env.provenance.source_system == "ITU_STANDARDS_GRAPH"


async def test_detect_reports_all_three_categories_for_the_named_document_only(make_client):
    async with make_client() as client:
        env = await call(client, "detect_standard_conflicts", doc_ids=["a.1"])
    items = env.data["conflicts"]
    assert [(i["category"], i["severity"], i["anchor"]) for i in items] == [
        ("SUPERSEDED_REFERENCE", "critical", "ITU-T A.1 -> ITU-T E.1 (2015)"),
        ("SUPERSEDED_REFERENCE", "critical", "ITU-T A.1 -> ITU-T W.1"),
        ("VERSION_DRIFT", "warning", "ITU-T E.1"),          # A.1 (2015) against A.2 (2019), which A.1 cites
        ("SUPERSEDED_REFERENCE", "warning", "ITU-T A.1 -> ITU-T S.1"),
        ("UNRESOLVED_REFERENCE", "info", "ITU-T A.1 -> ETSI X 1"),
    ]  # A.2 -> U.9 is unresolved too, but A.2 was not named
    assert env.data["summary"]["by_category"] == {
        "SUPERSEDED_REFERENCE": 3, "VERSION_DRIFT": 1, "UNRESOLVED_REFERENCE": 1,
    }
    assert env.data["scope"]["documents"] == 6 and env.provenance.edition_or_fetched_utc == "2026-01-02"
    withdrawn = items[1]
    assert withdrawn["target"] == {"doc_id": "ITU-T W.1", "status": "Withdrawn", "in_force_edition": None, "source_url": None}
    assert (withdrawn["cited_edition"], withdrawn["excerpt"]) == (None, "Verbatim line of edge 4")


async def test_ambiguous_citation_is_listed_as_a_note(make_client):
    async with make_client() as client:
        env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T A.3"])
    assert len(env.data["notes"]) == 1 and env.data["notes"][0].startswith("ITU-T A.3 -> ITU-T S.2 (2020):")
    assert "ITU-T A.3 -> ITU-T S.2 (2020)" not in {i["anchor"] for i in env.data["conflicts"]}


async def test_trace_reports_registry_statuses_in_the_srs_vocabulary(make_client):
    async with make_client() as client:
        env = await call(client, "trace_normative_refs", doc_id="A.1", depth=3)
    statuses = {item["doc_id"]: item["status"] for item in env.data["outbound"]}
    assert statuses == {
        "ETSI X 1": "External", "ITU-T A.2": "In Force", "ITU-T E.1": "In Force", "ITU-T W.1": "Withdrawn",
        "ITU-T A.3": "In Force", "ITU-T U.9": "Unknown", "ITU-T S.2": "In Force", "ITU-T S.1": "Superseded",
    }
    assert [item["doc_id"] for item in env.data["inbound"]] == ["ITU-T A.3", "ITU-T A.2"]
    assert env.total_available == 10 and env.truncated is False


async def test_subgraph_under_a_small_limit_keeps_seeds_and_conflicts_and_stays_consistent(make_client):
    limit = 5000
    async with make_client(max_payload_bytes=limit) as client:
        env = await call(client, "get_conflict_subgraph", doc_ids=["ITU-T A.1", "ITU-T O.1"], depth=2)
    assert serialized_size(env.model_dump(mode="json")) <= limit - limit // 8
    data = env.data
    node_ids = [node["id"] for node in data["nodes"]]
    assert node_ids[:2] == ["ITU-T A.1", "ITU-T O.1"]
    assert all(edge["source"] in node_ids and edge["target"] in node_ids for edge in data["edges"])
    assert linked_to_a_seed(data) == set(node_ids)
    assert data["edges"] and all(edge["conflict"] for edge in data["edges"])  # only conflict edges fit
    assert data["edges"][0]["severity"] == "critical" and data["edges"][0]["excerpt"]
    summary = data["summary"]
    assert summary["omitted_nodes"] > 0 and summary["omitted_edges"] > 0 and env.truncated is True
    assert summary["nodes"] + summary["omitted_nodes"] == 10
    assert summary["edges"] + summary["omitted_edges"] == 16
    assert env.total_available == 26
    assert any("are conflicts" in notice for notice in env.notices)


def linked_to_a_seed(data: dict[str, Any]) -> set[str]:
    """Documents that the returned edges join to a seed, ignoring edge direction."""
    linked = set(data["seed_doc_ids"])
    grew = True
    while grew:
        reached = {end for e in data["edges"] if {e["source"], e["target"]} & linked for end in (e["source"], e["target"])}
        grew = not reached <= linked
        linked |= reached
    return linked


def test_conflict_between_two_neighbours_brings_the_citation_that_links_it_to_the_seed(graph):
    """Seed W.1 is cited by A.1 and O.1. The conflict A.1 -> E.1 must not float free of the seed."""
    plan = SubgraphPlan(graph, ["ITU-T W.1"], 2)
    first = plan.data(1, all_excerpts=False)
    assert [edge["id"] for edge in first["edges"]] == ["e4"]  # critical and incident to the seed
    second = plan.data(2, all_excerpts=False)
    assert [edge["id"] for edge in second["edges"]] == ["e4", "e10"] and linked_to_a_seed(second) == {
        "ITU-T W.1", "ITU-T A.1", "ITU-T E.1",
    }
    whole = plan.data(plan.step_count, all_excerpts=False)
    drift = next(edge for edge in whole["edges"] if edge["id"] == "e16")  # A.3 -> ETSI X 1, two hops from the seed
    assert drift["conflict"] == "VERSION_DRIFT" and linked_to_a_seed(whole) == {node["id"] for node in whole["nodes"]}


def test_subgraph_plan_orders_conflicts_then_parsed_documents_then_normative_citations(graph):
    plan = SubgraphPlan(graph, ["ITU-T A.1"], 1)
    data = plan.data(plan.step_count, all_excerpts=True)
    assert data["summary"]["omitted_nodes"] == data["summary"]["omitted_edges"] == 0
    assert [node["id"] for node in data["nodes"]] == [
        "ITU-T A.1",                                                    # the seed
        "ITU-T E.1", "ITU-T W.1", "ITU-T S.1", "ETSI X 1", "ITU-T A.3",  # ends of the conflict edges, most severe first
        "ITU-T A.2",                                                    # the remaining parsed document
    ]
    assert [edge["id"] for edge in data["edges"]] == [
        "e10", "e4", "e5", "e16", "e12", "e7",   # conflicts: critical, warning, info; nearest to the seed first
        "e1",                                    # links ITU-T A.2 to the graph
        "e3", "e2", "e11", "e13",                # normative, nearest to the seed first
        "e8", "e15",                             # informative
    ]
    counts = {node["id"]: node["conflict_count"] for node in data["nodes"]}
    assert counts == {
        "ITU-T A.1": 4, "ITU-T E.1": 2, "ITU-T W.1": 1, "ITU-T S.1": 1, "ETSI X 1": 2, "ITU-T A.2": 0, "ITU-T A.3": 2,
    }
    for steps in range(plan.step_count + 1):  # every prefix of the plan is a consistent, connected graph
        cut = plan.data(steps, all_excerpts=False)
        ids = {node["id"] for node in cut["nodes"]}
        assert all(edge["source"] in ids and edge["target"] in ids for edge in cut["edges"])
        assert linked_to_a_seed(cut) == ids
        assert cut["summary"]["nodes"] + cut["summary"]["omitted_nodes"] == 7
        assert all(edge["excerpt"] is None for edge in cut["edges"] if edge["conflict"] is None)


async def test_missing_corpus_is_a_sanitized_error(make_client, tmp_path):
    async with make_client(corpus=tmp_path / "absent" / "corpus.db") as client:
        result = await client.call_tool("trace_normative_refs", {"doc_id": "ITU-T A.1"})
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is True and env.error.code == "CORPUS_UNAVAILABLE"
    assert "absent" not in env.model_dump_json()  # no file path in the error


async def test_statuses_date_falls_back_to_the_build_time(make_client, tmp_path):
    corpus = build_corpus(tmp_path / "corpus.db")
    conn = sqlite3.connect(corpus)
    conn.execute("UPDATE corpus_meta SET key = 'built_utc', value = '2026-03-04T05:06:07Z'")
    conn.commit()
    conn.close()
    async with make_client(corpus=corpus) as client:
        env = await call(client, "detect_standard_conflicts", doc_ids=["ITU-T A.2"])
    assert env.provenance.edition_or_fetched_utc == "2026-03-04T05:06:07Z"


# ---- term comparison -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "key"),
    [
        ("IMT-2020", "imt 2020"),
        ("imt\u20112020", "imt 2020"),                 # non-breaking hyphen
        ("  Network   Slices ", "network slice"),
        ("Quality of Experience (QoE)", "quality of experience"),
        ("software-defined networking", "software defined networking"),
        ("technologies", "technology"),
        ("access", "access"),
        ("'user plane'.", "user plane"),
    ],
)
def test_loose_key(written, key):
    assert loose_key(written) == key


def definition(doc: str, text: str, term: str = "widget") -> Definition:
    return Definition(term, term, doc, "3.1", text, None, "5")


def test_compare_groups_identical_texts_and_classes_the_others():
    variants = compare(
        [
            definition("ITU-T B.3", "A device that counts packets on one interface."),
            definition("ITU-T B.1", "A device that counts packets on one interface."),
            definition("ITU-T B.2", "A device that counts packets on one interface"),          # punctuation only
            definition("ITU-T B.4", "A device that counts the packets on one interface."),     # an article
            definition("ITU-T B.5", "Any function that drops traffic."),
        ]
    )
    assert [v.number for v in variants] == [1, 2, 3, 4]
    reference = variants[0]
    assert reference.is_reference and [d.doc_id for d in reference.definitions] == ["ITU-T B.1", "ITU-T B.3"]
    assert [(v.definitions[0].doc_id, v.divergence) for v in variants[1:]] == [
        ("ITU-T B.5", "substantive"), ("ITU-T B.4", "editorial"), ("ITU-T B.2", "editorial"),
    ]  # least similar first
    punctuation = variants[3]
    assert punctuation.similarity == 1.0
    assert [(d.op, d.reference, d.variant) for d in punctuation.diff] == [("replace", "interface.", "interface")]
    assert [(d.op, d.reference, d.variant) for d in variants[2].diff] == [("insert", "", "the")]
    assert overall_divergence(variants) == "substantive"
    assert overall_divergence(variants[:1]) == "identical" and overall_divergence(variants[:1] + variants[2:]) == "editorial"


def test_reference_tie_goes_to_the_lowest_document_id():
    variants = compare([definition("ITU-T B.2", "One text."), definition("ITU-T B.1", "Another text.")])
    assert variants[0].text == "Another text." and variants[0].definitions[0].anchor == "ITU-T B.1 §3.1"


def test_term_lookup_prefers_the_stored_term_and_reports_colliding_keys():
    index = TermIndex(
        [
            definition("ITU-T B.1", "x", term="data-plane"),
            definition("ITU-T B.2", "y", term="data plane"),
            definition("ITU-T B.3", "z", term="control plane"),
        ]
    )
    assert index.lookup("Data Plane").term == "data plane"            # stored spelling wins
    collision = index.lookup("data planes")
    assert (collision.kind, collision.term, collision.candidates) == ("partial", None, ("data plane", "data-plane"))
    assert index.lookup("plane").candidates == ("control plane", "data plane", "data-plane")
    assert index.lookup("the control plane of 5G").term == "control plane"   # the query contains a defined term
    assert index.lookup("contrl plane").closest == ("control plane",) and index.lookup("contrl plane").kind == "none"
    assert index.lookup("pl").kind == "none"
