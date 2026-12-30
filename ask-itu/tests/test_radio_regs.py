"""Suite B tools through the in-memory MCP client, against the real corpus (REQ-FN-201..205, REQ-DB-001, REQ-PF-001).

A private server carries only the Radio Regulations suite, so these tests do not depend on the
other suites or on the network. Facts asserted here were read in the Radio Regulations, Edition
of 2024, Article 5, 3 300-3 800 MHz.
"""

from __future__ import annotations

import dataclasses
import sqlite3
import statistics
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from mcp_server.governance import AuditLog, Envelope, GovernedMCPServer, serialized_size
from mcp_server.runtime import Runtime, set_runtime
from mcp_server.suites import radio_regs
from one_itu_common.config import get_settings

pytestmark = pytest.mark.anyio

BOUNDARY = "v1 corpus covers Article 5, 3 300-3 800 MHz, Edition of 2024"
SOURCE_URL = "https://www.itu.int/pub/R-REG-RR-2024"
PFD_FOOTNOTES = {"5.430A", "5.431B", "5.432A", "5.432B", "5.433A", "5.434A"}
P95_TARGET_MS = 150.0


@pytest.fixture
async def runtime(corpus_db_path: Path, tmp_path: Path) -> AsyncIterator[Runtime]:
    settings = dataclasses.replace(
        get_settings(), corpus_db=corpus_db_path, runtime_db=tmp_path / "runtime.db"
    )
    rt = Runtime(settings)
    set_runtime(rt)
    yield rt
    set_runtime(None)
    await rt.aclose()


@pytest.fixture
async def client(runtime: Runtime) -> AsyncIterator[Client]:
    server = GovernedMCPServer(
        "suite-b", version="0", log_level="ERROR", subscriptions=False,
        audit=AuditLog(runtime.runtime_db, "salt", 90), max_payload_bytes=runtime.settings.max_payload_bytes,
    )  # fmt: skip
    radio_regs.register(server)
    async with Client(server) as connected:
        yield connected


async def call(client: Client, tool: str, **arguments: Any) -> Envelope:
    result = await client.call_tool(tool, arguments)
    env = Envelope.model_validate(result.structured_content)
    assert result.is_error is (env.error is not None)
    assert serialized_size(result.structured_content) <= 16 * 1024
    return env


def stored_texts(corpus_db_path: Path) -> dict[str, str]:
    """Footnote texts read straight from corpus.db, to compare with what the tools return."""
    conn = sqlite3.connect(f"file:{corpus_db_path}?mode=ro", uri=True)
    try:
        return dict(conn.execute("SELECT footnote_id, verbatim_text FROM rr_footnotes"))
    finally:
        conn.close()


def rows_of(env: Envelope) -> list[tuple[str, str]]:
    return [(row["band_label"], row["region"]) for row in env.data["allocations"]]


# --------------------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------------------


async def test_the_four_tools_keep_their_pinned_signatures(client):
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    signatures = {name: list(tool.input_schema["properties"]) for name, tool in tools.items()}
    assert signatures == {
        "lookup_rr_article_allocation": ["freq_start_mhz", "freq_end_mhz", "region", "unit"],
        "resolve_rr_footnote": ["footnote_ids"],
        "search_rr_clauses": ["query", "country", "limit"],
        "explain_clause_with_anchors": ["footnote_id"],
    }
    lookup = tools["lookup_rr_article_allocation"].input_schema
    assert lookup["required"] == ["freq_start_mhz"]
    assert lookup["properties"]["region"]["enum"] == ["1", "2", "3", "All"]
    assert lookup["properties"]["unit"]["enum"] == ["MHz", "GHz"]
    ids = tools["resolve_rr_footnote"].input_schema["properties"]["footnote_ids"]
    assert (ids["minItems"], ids["maxItems"]) == (1, 15)
    limit = tools["search_rr_clauses"].input_schema["properties"]["limit"]
    assert (limit["minimum"], limit["maximum"], limit["default"]) == (1, 15, 10)
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True and tool.annotations.destructive_hint is False
        assert "provenance" in tool.output_schema["properties"]


async def test_prompt_template_locks_answers_to_anchors(client):
    prompts = (await client.list_prompts()).prompts
    assert [p.name for p in prompts] == ["rr_citation_locked_answer"]
    result = await client.get_prompt(
        "rr_citation_locked_answer", {"question": "Who may use 3 500 MHz in Kenya?"}
    )
    text = result.messages[0].content.text
    assert "Who may use 3 500 MHz in Kenya?" in text
    assert "provenance.exact_anchors" in text and "NOT_FOUND" in text and "not legal advice" in text


# --------------------------------------------------------------------------------------
# lookup_rr_article_allocation (REQ-FN-201, REQ-FN-205)
# --------------------------------------------------------------------------------------


async def test_3400_3600_region_1_matches_the_printed_table(client):
    env = await call(
        client, "lookup_rr_article_allocation", freq_start_mhz=3400, freq_end_mhz=3600, region="1"
    )
    assert env.total_available == 1 and env.truncated is False
    (row,) = env.data["allocations"]
    assert row["anchor"] == "RR Art.5 3400-3600 MHz R1"
    assert (row["band_label"], row["freq_start_mhz"], row["freq_end_mhz"], row["region"]) == (
        "3 400-3 600",
        3400,
        3600,
        "1",
    )
    assert row["services"] == [
        {"name": "FIXED", "category": "primary", "footnotes": []},
        {"name": "FIXED-SATELLITE (space-to-Earth)", "category": "primary", "footnotes": []},
        {"name": "MOBILE except aeronautical mobile", "category": "primary", "footnotes": ["5.430A"]},
        {"name": "Radiolocation", "category": "secondary", "footnotes": []},
    ]
    assert row["band_footnotes"] == ["5.431"] and row["footnote_ids"] == ["5.430A", "5.431"]
    assert (
        "5.431B" not in row["footnote_ids"]
    )  # the SRS acceptance line is wrong: 5.431B is a Region 2 footnote
    assert (row["source_page"], row["pdf_page"]) == ("RR5-91", 135)
    assert "CAPITALS" in env.data["capitals_convention"] and "secondary" in env.data["capitals_convention"]

    prov = env.provenance
    assert prov.source_system == "ITU_RR_2024" and prov.cache_status == "LOCAL_CORPUS"
    assert prov.verification_status == "VERIFIED_EXACT" and prov.edition_or_fetched_utc == "2024"
    assert prov.document_or_endpoint == "Radio Regulations, Edition of 2024, Volume 1, Article 5"
    assert prov.exact_anchors == ["RR Art.5 3400-3600 MHz R1", "RR 5.430A", "RR 5.431", "RR5-91", SOURCE_URL]


async def test_ghz_input_gives_the_same_rows_as_mhz(client):
    mhz = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3400, freq_end_mhz=3600)
    ghz = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3.4, freq_end_mhz=3.6, unit="GHz")
    assert ghz.data["allocations"] == mhz.data["allocations"]
    assert ghz.data["query"] == {
        "freq_start_mhz": 3400.0,
        "freq_end_mhz": 3600.0,
        "region": "All",
        "input_unit": "GHz",
    }
    assert ghz.provenance.verification_status == "VERIFIED_EXACT"


async def test_single_frequency_returns_the_band_that_contains_it(client):
    env = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3450)
    assert rows_of(env) == [("3 400-3 500", "2"), ("3 400-3 500", "3"), ("3 400-3 600", "1")]
    assert env.provenance.verification_status == "VERIFIED_EXACT" and env.notices == []


async def test_single_frequency_on_a_band_edge_returns_both_sides(client):
    env = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3400, region="1")
    assert rows_of(env) == [("3 300-3 400", "1"), ("3 400-3 600", "1")]
    assert any("band edge" in notice for notice in env.notices)


async def test_region_filter_and_ordering_over_the_whole_slice(client):
    region_2 = await call(
        client, "lookup_rr_article_allocation", freq_start_mhz=3300, freq_end_mhz=3800, region="2"
    )
    assert rows_of(region_2) == [
        ("3 300-3 400", "2"), ("3 400-3 500", "2"), ("3 500-3 600", "2"), ("3 600-3 700", "2"), ("3 700-4 200", "2"),
    ]  # fmt: skip
    everything = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3300, freq_end_mhz=3800)
    assert everything.total_available == 13 and everything.truncated is False
    keys = [(r["freq_start_mhz"], r["freq_end_mhz"], r["region"]) for r in everything.data["allocations"]]
    assert keys == sorted(keys)
    assert everything.provenance.verification_status == "VERIFIED_EXACT"
    assert sum(1 for anchor in everything.provenance.exact_anchors if anchor.startswith("RR 5.")) == 27


async def test_row_that_extends_past_the_slice_is_returned_as_printed(client):
    env = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3.75, unit="GHz")
    assert rows_of(env) == [("3 600-3 800", "1"), ("3 700-4 200", "2"), ("3 700-4 200", "3")]
    flags = [row["extends_beyond_corpus_slice"] for row in env.data["allocations"]]
    assert flags == [False, True, True]
    assert env.data["allocations"][1]["freq_end_mhz"] == 4200
    assert any("3 700-4 200 MHz (Regions 2 and 3) is returned as printed" in notice for notice in env.notices)


@pytest.mark.parametrize(
    "arguments",
    [
        {"freq_start_mhz": 100},
        {"freq_start_mhz": 3900, "freq_end_mhz": 4000, "region": "2"},
        {"freq_start_mhz": 5, "unit": "GHz"},
        {"freq_start_mhz": 3100, "freq_end_mhz": 3300},
        {"freq_start_mhz": 3800, "freq_end_mhz": 4200, "region": "1"},
    ],
)
async def test_frequency_outside_the_slice_is_not_found_with_the_boundary(client, arguments):
    env = await call(client, "lookup_rr_article_allocation", **arguments)
    assert env.error is None and env.total_available == 0
    assert env.data["allocations"] == []
    assert env.data["corpus_boundary"] == {
        "edition": "2024", "article": "5", "start_mhz": 3300.0, "end_mhz": 3800.0,
        "statement": BOUNDARY, "source_url": SOURCE_URL,
    }  # fmt: skip
    assert BOUNDARY in env.data["message"] and env.notices == [env.data["message"]]
    assert env.provenance.verification_status == "NOT_FOUND" and env.provenance.exact_anchors == []


async def test_partial_overlap_returns_the_rows_that_exist_and_names_the_gap(client):
    low = await call(
        client, "lookup_rr_article_allocation", freq_start_mhz=3200, freq_end_mhz=3350, region="2"
    )
    assert low.provenance.verification_status == "PARTIAL_MATCH"
    assert rows_of(low) == [("3 300-3 400", "2")]
    assert low.data["outside_corpus"] == ["3 200-3 300 MHz"]
    assert "3 200-3 300 MHz" in low.data["message"] and BOUNDARY in low.data["message"]

    high = await call(
        client, "lookup_rr_article_allocation", freq_start_mhz=3700, freq_end_mhz=3900, region="1"
    )
    assert high.provenance.verification_status == "PARTIAL_MATCH"
    assert rows_of(high) == [("3 600-3 800", "1")] and high.data["outside_corpus"] == ["3 800-3 900 MHz"]

    both = await call(client, "lookup_rr_article_allocation", freq_start_mhz=1000, freq_end_mhz=10000)
    assert both.total_available == 13
    assert both.data["outside_corpus"] == ["1 000-3 300 MHz", "3 800-10 000 MHz"]


async def test_single_frequency_on_the_corpus_edge_is_partial(client):
    env = await call(client, "lookup_rr_article_allocation", freq_start_mhz=3300)
    assert env.provenance.verification_status == "PARTIAL_MATCH"
    assert {label for label, _ in rows_of(env)} == {"3 300-3 400"}
    assert "below 3 300 MHz" in env.data["message"]


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"freq_start_mhz": 3600, "freq_end_mhz": 3400}, "freq_end_mhz"),
        ({"freq_start_mhz": 3400, "freq_end_mhz": 3400}, "freq_end_mhz"),
        ({"freq_start_mhz": 0}, "freq_start_mhz"),
        ({"freq_start_mhz": -3400}, "freq_start_mhz"),
        ({"freq_start_mhz": "abc"}, "freq_start_mhz"),
        ({"freq_start_mhz": 3400, "freq_end_mhz": 0}, "freq_end_mhz"),
        ({"freq_start_mhz": 3400, "region": "4"}, "region"),
        ({"freq_start_mhz": 3400, "region": "Region 1"}, "region"),
        ({"freq_start_mhz": 3400, "unit": "kHz"}, "unit"),
        ({"freq_start_mhz": 3400, "unit": "GHz"}, "freq_start_mhz"),
        ({"freq_start_mhz": 3400, "source_url": "http://evil.example"}, "source_url"),
        ({}, "freq_start_mhz"),
    ],
)
async def test_invalid_lookup_arguments_are_rejected_with_the_field(client, arguments, field):
    env = await call(client, "lookup_rr_article_allocation", **arguments)
    assert env.error.code == "VALIDATION_ERROR" and env.data is None
    assert field in {detail["field"] for detail in env.error.details}
    assert env.error.hint


# --------------------------------------------------------------------------------------
# resolve_rr_footnote (REQ-FN-202, REQ-FN-205)
# --------------------------------------------------------------------------------------


async def test_5430a_and_5431b_are_returned_verbatim(client, corpus_db_path):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.430A", "5.431B"])
    assert env.provenance.verification_status == "VERIFIED_EXACT" and env.total_available == 2
    stored = stored_texts(corpus_db_path)
    first, second = env.data["footnotes"]
    assert first["verbatim_text"] == stored["5.430A"] and second["verbatim_text"] == stored["5.431B"]
    assert first["verbatim_text"].startswith(
        "The allocation of the frequency band 3 400-3 600 MHz to the mobile"
    )
    assert "−154.5 dB(W/(m² · 4 kHz))" in first["verbatim_text"] and first["verbatim_text"].endswith(
        "(WRC-15)"
    )
    assert second["verbatim_text"].startswith("In Region 2, the frequency band 3 400-3 600 MHz is identified")

    assert (first["anchor"], first["found"], first["wrc_tag"], first["edition"]) == (
        "RR 5.430A",
        True,
        "WRC-15",
        "2024",
    )
    assert (first["source_page"], first["pdf_page"], first["lead_in"], first["countries"]) == (
        "RR5-93",
        137,
        None,
        [],
    )
    assert first["appears_in"] == [
        {"anchor": "RR Art.5 3400-3600 MHz R1", "region": "1", "attached_to": "service",
         "service": "MOBILE except aeronautical mobile"},
    ]  # fmt: skip
    assert [row["anchor"] for row in second["appears_in"]] == [
        "RR Art.5 3400-3500 MHz R2",
        "RR Art.5 3500-3600 MHz R2",
    ]
    assert env.provenance.exact_anchors == [
        "RR 5.430A", "RR 5.431B", "RR Art.5 3400-3600 MHz R1", "RR Art.5 3400-3500 MHz R2",
        "RR Art.5 3500-3600 MHz R2", "RR5-93", SOURCE_URL,
    ]  # fmt: skip


async def test_every_footnote_of_the_slice_resolves_to_its_stored_text(client, corpus_db_path):
    stored = stored_texts(corpus_db_path)
    assert len(stored) == 27
    for footnote_id, text in stored.items():
        env = await call(client, "resolve_rr_footnote", footnote_ids=[footnote_id])
        (record,) = env.data["footnotes"]
        assert record["verbatim_text"] == text and record["appears_in"], footnote_id


async def test_band_footnote_and_country_list_and_page_note(client):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.431", "5.429"])
    germany, additional = env.data["footnotes"]
    assert germany["countries"] == ["Germany"] and germany["lead_in"] == "Additional allocation"
    assert germany["appears_in"] == [
        {"anchor": "RR Art.5 3400-3600 MHz R1", "region": "1", "attached_to": "band"}
    ]
    assert len(additional["countries"]) == 43 and "Kenya" in additional["countries"]
    assert additional["page_note"].startswith("Pursuant to Resolution 99 (Rev. Dubai, 2018)")
    assert {row["anchor"] for row in additional["appears_in"]} == {
        "RR Art.5 3300-3400 MHz R1",
        "RR Art.5 3300-3400 MHz R3",
    }


async def test_unknown_footnote_has_no_text_and_states_the_boundary(client):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.999"])
    assert env.error is None and env.provenance.verification_status == "NOT_FOUND"
    assert env.provenance.exact_anchors == []
    (record,) = env.data["footnotes"]
    assert record == {
        "anchor": None, "footnote_id": "5.999", "found": False, "verbatim_text": None,
        "message": f"No. 5.999 is not in the v1 corpus, so no text is returned. {BOUNDARY}.",
    }  # fmt: skip
    assert BOUNDARY in env.data["message"] and env.data["found_count"] == 0
    assert len(env.data["corpus_boundary"]["footnote_ids"]) == 27


async def test_mix_of_known_and_unknown_footnotes_is_a_partial_match(client):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.430A", "5.340", "5.431B"])
    assert env.provenance.verification_status == "PARTIAL_MATCH" and env.total_available == 3
    assert [(r["footnote_id"], r["found"]) for r in env.data["footnotes"]] == [
        ("5.430A", True), ("5.340", False), ("5.431B", True),
    ]  # fmt: skip
    assert "RR 5.340" not in env.provenance.exact_anchors and "RR 5.430A" in env.provenance.exact_anchors
    assert env.data["found_count"] == 2 and any("5.340" in notice for notice in env.notices)


@pytest.mark.parametrize(
    "raw", ["5.430A", "No. 5.430A", "RR 5.430A", " 5.430a ", "RR No. 5.430A", "no 5.430a", "Nos. 5.430A"]
)
async def test_footnote_number_spellings_are_normalized(client, raw):
    env = await call(client, "resolve_rr_footnote", footnote_ids=[raw])
    (record,) = env.data["footnotes"]
    assert (record["footnote_id"], record["anchor"], record["found"]) == ("5.430A", "RR 5.430A", True)


async def test_duplicate_footnote_numbers_are_returned_once(client):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.431", "RR 5.431", "no. 5.431"])
    assert len(env.data["footnotes"]) == 1 and env.total_available == 1
    assert any("duplicate" in notice for notice in env.notices)


@pytest.mark.parametrize(
    ("footnote_ids", "field"),
    [
        (["abc"], "footnote_ids.0"),
        (["5.430A", "5"], "footnote_ids.1"),
        (["5.430A'; DROP TABLE rr_footnotes;--"], "footnote_ids.0"),
        (["5.43000"], "footnote_ids.0"),
        (["5.430A 5.431B"], "footnote_ids.0"),
        ([""], "footnote_ids.0"),
        ([], "footnote_ids"),
        (["5.430A"] * 16, "footnote_ids"),
        ("5.430A", "footnote_ids"),
    ],
)
async def test_malformed_footnote_numbers_are_rejected(client, footnote_ids, field):
    env = await call(client, "resolve_rr_footnote", footnote_ids=footnote_ids)
    assert env.error.code == "VALIDATION_ERROR" and env.data is None
    assert field in {detail["field"] for detail in env.error.details}


async def test_cross_referenced_provision_outside_the_corpus_is_flagged_not_invented(client):
    env = await call(
        client, "resolve_rr_footnote", footnote_ids=["5.432", "5.433B", "5.430A", "5.33", "9.21"]
    )
    category, by_reference, imt, provision_533, provision_921 = env.data["footnotes"]
    outside = {"in_corpus": False, "note": "referenced, text not in the v1 corpus"}
    assert category["cross_references"] == {"provisions": [{"reference": "No. 5.33", **outside}]}
    assert by_reference["cross_references"] == {
        "footnotes": [{"reference": "No. 5.434A", "in_corpus": True, "anchor": "RR 5.434A"}]
    }
    assert imt["cross_references"] == {
        "provisions": [{"reference": f"No. {n}", **outside} for n in ("9.21", "9.17", "9.18")],
        "tables": [{"reference": "Table 21-4", **outside}],
    }
    for missing in (provision_533, provision_921):
        assert missing["found"] is False and missing["verbatim_text"] is None and missing["anchor"] is None
    assert env.provenance.verification_status == "PARTIAL_MATCH"


async def test_fifteen_long_footnotes_are_truncated_under_the_payload_limit(client):
    ids = ["5.430A", "5.431B", "5.432A", "5.432B", "5.433A", "5.149", "5.429", "5.429A", "5.429B", "5.434B",
           "5.434A", "5.435B", "5.429D", "5.429F", "5.282"]  # fmt: skip
    env = await call(client, "resolve_rr_footnote", footnote_ids=ids)
    assert env.truncated is True and env.total_available == 15
    kept = env.data["footnotes"]
    assert 0 < len(kept) < 15 and [r["footnote_id"] for r in kept] == ids[: len(kept)]
    assert all(record["verbatim_text"].endswith(")") for record in kept)  # whole texts, none cut mid-way
    assert any("Truncated" in notice for notice in env.notices)


async def test_truncated_footnote_answer_cites_only_the_footnotes_it_returns(client):
    """An anchor in `exact_anchors` licenses a citation, so it must not name a footnote whose text was cut."""
    ids = ["5.429", "5.429A", "5.429B", "5.429C", "5.429D", "5.429E", "5.429F", "5.430", "5.430A", "5.431",
           "5.431A", "5.431B", "5.432", "5.432A", "5.432B"]  # fmt: skip
    env = await call(client, "resolve_rr_footnote", footnote_ids=ids)
    kept = [record["footnote_id"] for record in env.data["footnotes"]]
    omitted = ids[len(kept) :]
    assert env.truncated is True and env.total_available == 15 and kept and omitted
    cited = [anchor for anchor in env.provenance.exact_anchors if anchor.startswith("RR 5.")]
    assert cited == [f"RR {footnote_id}" for footnote_id in kept]
    assert env.data["omitted_footnote_ids"] == omitted
    assert any(all(footnote_id in notice for footnote_id in omitted) for notice in env.notices)
    again = await call(client, "resolve_rr_footnote", footnote_ids=omitted)
    assert again.truncated is False and [r["footnote_id"] for r in again.data["footnotes"]] == omitted


async def test_footnote_answer_that_fits_is_not_marked_truncated(client):
    env = await call(client, "resolve_rr_footnote", footnote_ids=["5.430A", "5.431B", "5.999"])
    assert env.truncated is False and "omitted_footnote_ids" not in env.data
    assert not any("Truncated" in notice for notice in env.notices)


# --------------------------------------------------------------------------------------
# search_rr_clauses (REQ-FN-203)
# --------------------------------------------------------------------------------------


async def test_search_for_kenya_finds_the_three_footnotes_that_list_it(client):
    env = await call(client, "search_rr_clauses", query="Kenya")
    assert env.provenance.verification_status == "VERIFIED_EXACT" and env.total_available == 3
    assert {r["footnote_id"] for r in env.data["results"]} == {"5.429", "5.429B", "5.434B"}
    for result in env.data["results"]:
        assert "«Kenya»" in result["snippet"] and result["countries_matched"] == ["Kenya"]
        assert result["anchor"] == f"RR {result['footnote_id']}" and result["wrc_tag"] == "WRC-23"
        assert result["source_page"].startswith("RR5-") and result["score"] > 0
    assert env.data["query"] == {"text": "Kenya", "terms": ["Kenya"], "operator": "AND", "country": None}
    assert env.provenance.exact_anchors[:3] == [r["anchor"] for r in env.data["results"]]


async def test_search_for_imt_finds_every_footnote_that_names_it(client, corpus_db_path):
    expected = {footnote_id for footnote_id, text in stored_texts(corpus_db_path).items() if "IMT" in text}
    assert len(expected) == 12
    env = await call(client, "search_rr_clauses", query="IMT", limit=15)
    assert {r["footnote_id"] for r in env.data["results"]} == expected and env.total_available == 12
    scores = [r["score"] for r in env.data["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all("«IMT»" in r["snippet"] for r in env.data["results"])

    limited = await call(client, "search_rr_clauses", query="imt", limit=3)
    assert len(limited.data["results"]) == 3 and limited.total_available == 12
    assert [r["footnote_id"] for r in limited.data["results"]] == [
        r["footnote_id"] for r in env.data["results"][:3]
    ]


async def test_quoted_phrase_must_match_as_a_phrase(client):
    phrase = await call(client, "search_rr_clauses", query='"power flux-density"', limit=15)
    assert {r["footnote_id"] for r in phrase.data["results"]} == PFD_FOOTNOTES
    assert phrase.data["query"]["terms"] == ["power flux-density"]

    hyphenated = await call(client, "search_rr_clauses", query="fixed-satellite", limit=15)
    assert {r["footnote_id"] for r in hyphenated.data["results"]} == {"5.433", "5.434", "5.434A", "5.435B"}
    assert all("«fixed-satellite»" in r["snippet"] for r in hyphenated.data["results"])

    reversed_words = await call(client, "search_rr_clauses", query='"density flux"')
    assert (
        reversed_words.provenance.verification_status == "NOT_FOUND" and reversed_words.data["results"] == []
    )


@pytest.mark.parametrize("spelling", ["Kenya", "kenya", "KENYA", " Kenya ", "KEN"])
async def test_country_filter_ignores_case(client, spelling):
    env = await call(client, "search_rr_clauses", query="IMT", country=spelling)
    assert {r["footnote_id"] for r in env.data["results"]} == {"5.429B", "5.434B"}
    assert all(r["countries_matched"] == ["Kenya"] for r in env.data["results"])
    assert env.provenance.verification_status == "VERIFIED_EXACT"


@pytest.mark.parametrize("spelling", ["Cote d'Ivoire", "côte d’ivoire", "COTE DIVOIRE", "Ivory Coast"])
async def test_country_filter_ignores_accents_and_apostrophes(client, spelling):
    env = await call(client, "search_rr_clauses", query="frequency band", country=spelling, limit=15)
    assert {r["footnote_id"] for r in env.data["results"]} == {"5.429", "5.429B", "5.434B"}
    matched = {name for r in env.data["results"] for name in r["countries_matched"]}
    assert matched == {"Côte d'Ivoire", "Côte d’Ivoire"}  # both apostrophes occur in the treaty text


async def test_country_filter_tells_exact_names_from_partial_ones(client):
    exact = await call(client, "search_rr_clauses", query="IMT", country="Guinea", limit=15)
    assert {name for r in exact.data["results"] for name in r["countries_matched"]} == {"Guinea"}
    assert exact.notices == []

    korea = await call(client, "search_rr_clauses", query="IMT", country="South Korea")
    assert {r["footnote_id"] for r in korea.data["results"]} == {"5.432A", "5.433A"}
    assert all(r["countries_matched"] == ["Korea (Rep. of)"] for r in korea.data["results"])

    partial = await call(client, "search_rr_clauses", query="IMT", country="Netherlands")
    assert [r["footnote_id"] for r in partial.data["results"]] == ["5.435B"]
    assert partial.provenance.verification_status == "PARTIAL_MATCH"
    assert any("part of a name" in notice for notice in partial.notices)


async def test_country_that_no_footnote_lists_is_not_found(client):
    env = await call(client, "search_rr_clauses", query="IMT", country="Atlantis")
    assert env.provenance.verification_status == "NOT_FOUND" and env.total_available == 0
    assert env.data["results"] == [] and BOUNDARY in env.data["message"]
    assert env.data["corpus_boundary"]["statement"] == BOUNDARY and env.provenance.exact_anchors == []


async def test_search_falls_back_to_any_word_and_says_so(client):
    env = await call(client, "search_rr_clauses", query="radionavigation unicorn")
    assert env.data["query"]["operator"] == "OR" and env.provenance.verification_status == "PARTIAL_MATCH"
    assert [r["footnote_id"] for r in env.data["results"]] == ["5.430"]
    assert any("at least one" in notice for notice in env.notices)

    nothing = await call(client, "search_rr_clauses", query="unicorn zebra")
    assert nothing.provenance.verification_status == "NOT_FOUND" and nothing.data["results"] == []


async def test_search_for_a_footnote_number_ranks_that_footnote_first(client):
    env = await call(client, "search_rr_clauses", query="5.434A")
    assert [r["footnote_id"] for r in env.data["results"]][0] == "5.434A"
    assert {r["footnote_id"] for r in env.data["results"]} == {"5.434A", "5.433B", "5.434B"}


HOSTILE_QUERIES = [
    '"unbalanced kenya', 'kenya"', '"kenya" "', "kenya)", "(kenya", "((kenya OR imt)", "kenya AND", "AND kenya",
    "NOT kenya", "kenya NOT imt", "kenya OR", "NEAR(kenya imt, 5)", "kenya NEAR/2 imt", "footnote_id:5.430A",
    "footnote_id : kenya", "{footnote_id verbatim_text}: kenya", "- footnote_id: kenya", "kenya*", "ken*", "*kenya",
    "^kenya", "kenya ^ imt", "kenya; DROP TABLE rr_footnotes;--", "kenya' OR '1'='1", "kenya\\", "kenya\x00imt",
    "kenya + imt", "kenya - imt", "+kenya -imt", "kenya,imt", "kenya : : imt", 'kenya "AND" imt', "rr_clauses_fts MATCH kenya",
    "kenya\nimt", "kenya\t\timt", "😀 kenya", "kenya " * 28, "a" * 200,
]  # fmt: skip


@pytest.mark.parametrize("query", HOSTILE_QUERIES)
async def test_hostile_search_input_is_read_as_plain_words(client, runtime, query):
    env = await call(client, "search_rr_clauses", query=query, limit=15)
    assert env.error is None, env.error
    assert env.provenance.source_system == "ITU_RR_2024"
    if "kenya" in query:  # the word is still searched, whatever surrounds it
        assert {"5.429", "5.429B", "5.434B"} & {r["footnote_id"] for r in env.data["results"]}
    assert runtime.corpus.execute("SELECT count(*) FROM rr_footnotes").fetchone()[0] == 27


@pytest.mark.parametrize("query", ["*", "(((", '"', '""', '"""', "---", ": ; ,", " ", "^", "\\", "'"])
async def test_query_without_any_word_is_a_validation_error(client, query):
    env = await call(client, "search_rr_clauses", query=query)
    assert env.error.code == "VALIDATION_ERROR"
    assert env.error.details == [
        {
            "field": "query",
            "rule": "no_searchable_terms",
            "message": "The query contains no letters or digits.",
        }
    ]


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"query": "k" * 5000}, "query"),
        ({"query": ""}, "query"),
        ({"query": "IMT", "limit": 0}, "limit"),
        ({"query": "IMT", "limit": 16}, "limit"),
        ({"query": "IMT", "country": "K"}, "country"),
        ({"query": "IMT", "country": "x" * 81}, "country"),
        ({"query": "IMT", "country": "()"}, "country"),
        ({"query": "IMT", "region": "1"}, "region"),
    ],
)
async def test_invalid_search_arguments_are_rejected(client, arguments, field):
    env = await call(client, "search_rr_clauses", **arguments)
    assert env.error.code == "VALIDATION_ERROR"
    assert field in {detail["field"] for detail in env.error.details}


async def test_column_filter_syntax_is_searched_as_words(client):
    env = await call(client, "search_rr_clauses", query="footnote_id:5.430A")
    assert env.data["query"]["terms"] == ["footnote", "id", "5.430A"]
    assert env.data["query"]["operator"] == "OR"  # no footnote contains the words "footnote" and "id"
    assert env.data["results"][0]["footnote_id"] == "5.430A"


# --------------------------------------------------------------------------------------
# explain_clause_with_anchors (REQ-FN-204, LIM-05)
# --------------------------------------------------------------------------------------


async def test_explain_returns_the_req_fn_204_fields_with_the_verbatim_text(client):
    env = await call(client, "explain_clause_with_anchors", footnote_id="No. 5.430a")
    data = env.data
    assert {
        "binding_scope", "affected_services", "geographic_applicability", "technical_conditions", "cited_anchors",
        "plain_language", "unparsed_text", "verbatim_text", "not_legal_advice",
    } <= set(data)  # fmt: skip
    assert (data["found"], data["anchor"], data["footnote_id"]) == (True, "RR 5.430A", "5.430A")
    assert data["binding_scope"]["clause_type"] == "IMT identification"
    assert data["verbatim_text"].endswith("(WRC-15)") and data["unparsed_text"] == []
    assert "not legal" in data["not_legal_advice"] and data["not_legal_advice"] in env.notices
    assert env.provenance.verification_status == "VERIFIED_EXACT"
    assert env.provenance.exact_anchors == ["RR 5.430A", "RR Art.5 3400-3600 MHz R1", "RR5-93", SOURCE_URL]
    assert (
        "RR 9.21" not in env.provenance.exact_anchors
    )  # cited by the footnote, but its text is not in the corpus


async def test_every_footnote_of_the_slice_can_be_explained_without_truncation(client, runtime):
    ids = [row[0] for row in runtime.corpus.execute("SELECT footnote_id FROM rr_footnotes")]
    for footnote_id in ids:
        env = await call(client, "explain_clause_with_anchors", footnote_id=footnote_id)
        assert env.error is None and env.truncated is False, footnote_id
        assert env.provenance.verification_status == "VERIFIED_EXACT"
        assert env.data["plain_language"] and env.data["cited_anchors"][0]["anchor"] == f"RR {footnote_id}"


async def test_explain_of_a_footnote_outside_the_corpus_is_not_found(client):
    for footnote_id in ("5.340", "9.21"):
        env = await call(client, "explain_clause_with_anchors", footnote_id=footnote_id)
        assert env.error is None and env.provenance.verification_status == "NOT_FOUND"
        assert env.data["found"] is False and BOUNDARY in env.data["message"]
        assert "verbatim_text" not in env.data and "plain_language" not in env.data
        assert env.data["corpus_boundary"]["statement"] == BOUNDARY and env.provenance.exact_anchors == []


@pytest.mark.parametrize("footnote_id", ["", "five", "5.430A OR 1=1", "5.430A, 5.431B", "x" * 25])
async def test_explain_rejects_malformed_footnote_numbers(client, footnote_id):
    env = await call(client, "explain_clause_with_anchors", footnote_id=footnote_id)
    assert env.error.code == "VALIDATION_ERROR"
    assert env.error.details[0]["field"] == "footnote_id"


# --------------------------------------------------------------------------------------
# Read-only corpus, audit, latency (REQ-DB-001, REQ-FN-004, REQ-PF-001)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO rr_footnotes (footnote_id, verbatim_text, edition, source_page) VALUES ('5.999', 'x', '2024', 'p')",
        "UPDATE rr_footnotes SET verbatim_text = 'tampered' WHERE footnote_id = '5.430A'",
        "DELETE FROM rr_allocations",
        "INSERT INTO rr_clauses_fts (footnote_id, verbatim_text, countries_json) VALUES ('5.999', 'x', '')",
        "CREATE TABLE intruder (x)",
        "DROP TABLE rr_footnotes",
    ],
)
async def test_write_on_the_corpus_connection_raises_operational_error(runtime, statement):
    with pytest.raises(sqlite3.OperationalError):
        runtime.corpus.execute(statement)
    assert runtime.corpus.execute("SELECT count(*) FROM rr_footnotes").fetchone()[0] == 27
    assert runtime.corpus.execute("SELECT count(*) FROM rr_allocations").fetchone()[0] == 13


async def test_each_call_writes_one_audit_row_with_the_corpus_status(client, runtime):
    await call(client, "lookup_rr_article_allocation", freq_start_mhz=3500)
    await call(client, "resolve_rr_footnote", footnote_ids=["5.999"])
    await call(client, "search_rr_clauses", query="***")
    rows = runtime.runtime_db.query("SELECT * FROM audit_log ORDER BY id")
    assert [
        (r["tool_name"], r["cache_status"], r["verification_status"], r["status_code"], r["error_code"])
        for r in rows
    ] == [
        ("lookup_rr_article_allocation", "LOCAL_CORPUS", "VERIFIED_EXACT", 200, None),
        ("resolve_rr_footnote", "LOCAL_CORPUS", "NOT_FOUND", 200, None),
        ("search_rr_clauses", "LOCAL_CORPUS", "NOT_FOUND", 400, "VALIDATION_ERROR"),
    ]


async def test_p95_latency_of_each_tool_is_within_the_target(client):
    calls = {
        "lookup_rr_article_allocation": {"freq_start_mhz": 3300, "freq_end_mhz": 3800},
        "resolve_rr_footnote": {"footnote_ids": ["5.430A", "5.431B", "5.429", "5.999"]},
        "search_rr_clauses": {"query": 'IMT "fixed-satellite" Kenya', "country": "Kenya", "limit": 15},
        "explain_clause_with_anchors": {"footnote_id": "5.432B"},
    }
    for tool, arguments in calls.items():
        await client.call_tool(tool, arguments)  # the first call pays for imports and caches
        timings = []
        for _ in range(200):
            started = time.perf_counter()
            result = await client.call_tool(tool, arguments)
            timings.append((time.perf_counter() - started) * 1000)
            assert result.is_error is False
        p95 = statistics.quantiles(timings, n=20)[18]
        assert p95 <= P95_TARGET_MS, f"{tool}: p95 {p95:.1f} ms"
