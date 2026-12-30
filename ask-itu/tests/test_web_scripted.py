"""Scripted synthesis and the replay capture tool (REQ-FN-404, SAD ADR-007).

The fake gateway answers with the envelopes recorded from the real server, so these tests show
that the shipped transcripts are what the current templates produce from those envelopes.
"""

from __future__ import annotations

import json

import pytest

from test_web_support import FakeGateway, make_envelope
from web_app import capture_replays
from web_app.capture_replays import CaptureError, capture_scripted
from web_app.citations import AnchorIndex, enforce, validate
from web_app.events import TurnEvents
from web_app.hero_prompts import HERO_PROMPTS
from web_app.replays import SEED_DIR, Transcript
from web_app.scripted import CLOSING, TEMPLATES, render_record, run_scripted_plan
from web_app.tool_catalog import TOOL_SUITES
from web_app.tool_session import ToolRecord, ToolSession

pytestmark = pytest.mark.anyio

HERO = HERO_PROMPTS[0]
UPSTREAM_DOWN = make_envelope(
    None, source="ITU_DATAHUB_V2", cache="MISS", verification="NOT_FOUND",
    error={"code": "UPSTREAM_UNAVAILABLE", "message": "The ITU DataHub API did not answer and no cached copy exists.", "retryable": True},
)


async def discard(event_type: str, data: dict) -> None:
    return None


def record_of(tool: str, envelope: dict) -> ToolRecord:
    return ToolRecord("c1", tool, TOOL_SUITES[tool], {}, envelope, envelope.get("error") is not None, 1.0, "script")


def stored_answer(prompt_id: str) -> str:
    document = json.loads((SEED_DIR / f"{prompt_id}.json").read_text(encoding="utf-8"))
    return "".join(event["data"]["text"] for event in document["events"] if event["type"] == "answer_token")


def test_every_tool_has_a_template():
    assert set(TEMPLATES) == set(TOOL_SUITES)


@pytest.mark.parametrize("hero", HERO_PROMPTS, ids=lambda hero: hero.id)
async def test_scripted_answer_passes_the_validator_and_equals_the_shipped_transcript(hero):
    gateway = FakeGateway()
    tools = ToolSession(gateway, TurnEvents(discard), "scripted-test")
    report = await run_scripted_plan(hero, tools)

    assert report.ok and report.removed == [] and report.unanchored == []
    assert report.answer == stored_answer(hero.id)  # the transcript on disk is current
    assert report.answer.endswith(CLOSING) and "without a language model" in report.answer
    assert [name for name, _, _ in gateway.calls] == [step.tool for round_ in hero.plan for step in round_]
    assert {record.suite for record in tools.records} == set(hero.suites)
    assert all(session == "scripted-test" for _, _, session in gateway.calls)


async def test_hero_answer_states_figures_footnotes_and_conflicts_with_their_anchors():
    report = await run_scripted_plan(HERO, ToolSession(FakeGateway(), TurnEvents(discard), "scripted-test"))
    cited = {source.anchor for source in report.cited}
    assert {"IT_NET_USER:KEN:2024", "IT_NET_USER:MAR:2024", "RR 5.430A", "RR 5.431"} <= cited
    assert any(anchor.startswith("ITU-T Y.3102 ->") for anchor in cited)
    assert "Kenya" in report.answer and "Morocco" in report.answer and "World Bank Data360" in report.answer
    assert {"compare_countries_connectivity", "lookup_rr_article_allocation", "detect_standard_conflicts"} <= {
        source.tool for source in report.cited
    }


async def test_scripted_answer_survives_a_suite_that_is_down():
    gateway = FakeGateway()
    gateway.overrides["compare_countries_connectivity"] = UPSTREAM_DOWN
    report = await run_scripted_plan(HERO, ToolSession(gateway, TurnEvents(discard), "scripted-test"))
    assert report.ok
    assert "`compare_countries_connectivity` returned no data: The ITU DataHub API did not answer" in report.answer
    assert "IT_NET_USER" not in report.answer and "RR 5.430A" in report.answer  # the other suites are unaffected


@pytest.mark.parametrize("tool", sorted(TOOL_SUITES))
def test_templates_state_nothing_when_a_tool_returned_nothing(tool):
    index = AnchorIndex()
    for envelope in (UPSTREAM_DOWN, make_envelope({"message": "Outside the v1 corpus."}, verification="NOT_FOUND"), make_envelope({})):
        index.add_result("c1", tool, envelope)
        text = "\n".join(render_record(record_of(tool, envelope)))
        assert text.strip()
        assert validate(text, index).ok, text
        assert enforce(text, index).answer == text


async def test_capture_produces_a_storable_transcript():
    transcript = await capture_scripted(HERO, FakeGateway())
    assert transcript.synthesis == "scripted" and transcript.model is None and transcript.prompt == HERO.prompt
    kinds = [event["type"] for event in transcript.events]
    assert kinds.count("answer_token") == 1 and kinds[-1] == "citations" and "graph_update" in kinds
    assert transcript.tool_calls == 5
    assert Transcript.from_document(json.loads(transcript.to_json())) == transcript


async def test_capture_refuses_an_answer_that_fails_the_validator(monkeypatch):
    async def unsupported_answer(hero, tools):
        return validate("Kenya reached 97 % coverage in 2024.", tools.anchors)

    monkeypatch.setattr(capture_replays, "run_scripted_plan", unsupported_answer)
    with pytest.raises(CaptureError, match="citation validator"):
        await capture_scripted(HERO, FakeGateway())


def test_a_truncated_footnote_result_names_what_the_server_left_out():
    """The MCP server lists the footnotes it dropped under the payload limit in `data.omitted_footnote_ids`."""
    envelope = make_envelope(
        {
            "footnotes": [
                {
                    "anchor": "RR 5.149", "footnote_id": "5.149", "found": True, "wrc_tag": "WRC-07", "source_page": "RR5-29",
                    "verbatim_text": "In making assignments in the bands 1 610.6-1 613.8 MHz and 1 718.8-1 722.2 MHz, administrations are urged to protect the radio astronomy service.",
                    "appears_in": [],
                }
            ],
            "found_count": 3, "requested_count": 3, "omitted_footnote_ids": ["5.430A", "5.431"],
        },
        anchors=["RR 5.149", "https://www.itu.int/pub/R-REG-RR-2024"],
        notices=["Truncated `footnotes`: kept 1 of 3 records to stay under 16384 bytes. Not returned: 5.430A, 5.431."],
    )
    envelope["truncated"], envelope["total_available"] = True, 3
    index = AnchorIndex()
    index.add_result("c1", "resolve_rr_footnote", envelope, {"footnote_ids": ["5.149", "5.430A", "5.431"]})
    text = "\n".join(render_record(record_of("resolve_rr_footnote", envelope)))
    assert "Not returned in this call, to stay under the payload limit: No. 5.430A, 5.431." in text
    assert "1 610.6-1 613.8 MHz" in text  # a quoted band with a thousands separator is found in the cited result
    report = validate(text, index)
    assert report.ok, report.problems
    assert enforce(text, index).answer == text
