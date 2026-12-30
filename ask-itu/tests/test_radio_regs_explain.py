"""Rule-based footnote decomposition of Suite B (REQ-FN-204, LIM-05), against the real corpus.

Two kinds of test: invariants that must hold for all 27 footnotes of the slice (every excerpt is
verbatim, every word is accounted for), and facts checked by eye in the treaty text for single footnotes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mcp_server.suites import rr_corpus
from mcp_server.suites.rr_corpus import Footnote
from mcp_server.suites.rr_explain import explain
from one_itu_common.db import corpus_meta, open_corpus

PFD_FOOTNOTES = ("5.430A", "5.431B", "5.432A", "5.432B", "5.433A", "5.434A")
BORDER = "at the border of the territory of any other administration"
OUTSIDE = {"in_corpus": False, "note": "referenced, text not in the v1 corpus"}

CLAUSE_TYPES = {
    "5.149": ["Use restriction"],
    "5.282": ["Use restriction"],
    "5.429": ["Additional allocation", "Use restriction"],
    "5.429A": ["Additional allocation", "Use restriction"],
    "5.429B": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.429C": ["Different category of service", "Use restriction"],
    "5.429D": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.429E": ["Additional allocation", "Use restriction"],
    "5.429F": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.429G": ["Use restriction"],
    "5.430": ["Additional allocation"],
    "5.430A": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.431": ["Additional allocation"],
    "5.431A": ["Technical condition / coordination"],
    "5.431B": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.432": ["Different category of service"],
    "5.432A": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.432B": [
        "Different category of service",
        "IMT identification",
        "Technical condition / coordination",
        "Use restriction",
    ],
    "5.433": ["Allocation statement", "Use restriction"],
    "5.433A": ["IMT identification", "Technical condition / coordination", "Use restriction"],
    "5.433B": ["IMT identification", "Technical condition / coordination"],
    "5.434": ["IMT identification", "Technical condition / coordination"],
    "5.434A": ["Technical condition / coordination", "Use restriction"],
    "5.434B": ["IMT identification", "Technical condition / coordination"],
    "5.435": ["Use restriction"],
    "5.435A": ["Different category of service"],
    "5.435B": ["IMT identification", "Technical condition / coordination"],
}


@pytest.fixture(scope="module")
def corpus(corpus_db_path: Path) -> Iterator[dict[str, Any]]:
    conn = open_corpus(corpus_db_path)
    ids = rr_corpus.corpus_footnote_ids(conn)
    yield {
        "ids": ids,
        "boundary": rr_corpus.load_boundary(corpus_meta(conn)),
        "footnotes": rr_corpus.footnotes_by_id(conn, ids),
        "rows": rr_corpus.attachments(conn, ids),
    }
    conn.close()


@pytest.fixture(scope="module")
def explained(corpus: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        footnote_id: explain(
            corpus["footnotes"][footnote_id], corpus["rows"][footnote_id], corpus["ids"], corpus["boundary"]
        )
        for footnote_id in corpus["ids"]
    }


def conditions(explanation: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [c for c in explanation["technical_conditions"] if c["type"] == kind]


def statements(explanation: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [s for s in explanation["binding_scope"]["statements"] if s["type"] == kind]


def services(explanation: dict[str, Any]) -> set[tuple[str, str, str | None]]:
    return {(s["service"], s["role"], s["category"]) for s in explanation["affected_services"]}


def cited(explanation: dict[str, Any], kind: str) -> list[str]:
    return [c["anchor"] for c in explanation["cited_anchors"] if c["kind"] == kind]


def quoted_strings(node: Any) -> Iterator[str]:
    """Every string that the output presents as a quotation of the footnote."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("excerpt", "countries_excerpt", "sentence") and isinstance(value, str):
                yield value
            elif key in ("derived_from", "unrecognised"):
                yield from value
            else:
                yield from quoted_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from quoted_strings(item)


# --------------------------------------------------------------------------------------
# Invariants over the 27 footnotes
# --------------------------------------------------------------------------------------


def test_the_slice_has_27_footnotes_and_each_has_a_clause_type(explained):
    assert {
        i: [t["value"] for t in e["binding_scope"]["clause_types"]] for i, e in explained.items()
    } == CLAUSE_TYPES
    for footnote_id, explanation in explained.items():
        assert explanation["binding_scope"]["clause_type"] == CLAUSE_TYPES[footnote_id][0]


def test_every_excerpt_is_a_verbatim_part_of_the_footnote(explained):
    for footnote_id, explanation in explained.items():
        quotes = list(quoted_strings(explanation))
        assert quotes, footnote_id
        for quote in quotes:
            assert quote and quote in explanation["verbatim_text"], (footnote_id, quote)


def test_every_text_field_of_a_fact_is_a_verbatim_part_of_the_footnote(explained):
    for footnote_id, explanation in explained.items():
        for fact in [*explanation["binding_scope"]["statements"], *explanation["technical_conditions"]]:
            for name, value in fact.items():
                texts = [value] if isinstance(value, str) else value if isinstance(value, list) else []
                for text in texts if name != "type" else []:
                    assert text in explanation["verbatim_text"], (footnote_id, fact["type"], name, text)


def test_every_word_is_accounted_for_except_one_descriptive_sentence(explained):
    unparsed = {i: e["unparsed_text"] for i, e in explained.items() if e["unparsed_text"]}
    emissions = "Emissions from spaceborne or airborne stations can be particularly serious sources of interference to the radio astronomy service"
    assert unparsed == {
        "5.149": [
            {"sentence": f"{emissions} (see Nos. 4.5 and 4.6 and Article 29).", "unrecognised": [emissions]}
        ]
    }


def test_cited_provisions_agree_with_the_cross_references_found_at_ingestion(corpus, explained):
    for footnote_id, explanation in explained.items():
        stored = corpus["footnotes"][footnote_id].cross_refs
        numbers = {
            anchor.removeprefix("RR ")
            for kind in ("provision", "footnote")
            for anchor in cited(explanation, kind)
        }
        assert numbers == set(stored["provisions"]) | set(stored["footnotes"]), footnote_id
        assert {a.removeprefix("RR Table ") for a in cited(explanation, "table")} == set(stored["tables"]), (
            footnote_id
        )
        assert {a.removeprefix("Resolution ") for a in cited(explanation, "resolution")} == set(
            stored["resolutions"]
        )
        assert {a.removeprefix("RR Article ") for a in cited(explanation, "article")} == set(
            stored["articles"]
        )


def test_country_list_is_the_stored_one_and_is_located_in_the_text(corpus, explained):
    with_countries = 0
    for footnote_id, explanation in explained.items():
        geography = explanation["geographic_applicability"]
        assert geography["countries"] == list(corpus["footnotes"][footnote_id].countries)
        if geography["countries"]:
            with_countries += 1
            assert geography["countries_excerpt"].lower().startswith("in "), footnote_id
            assert all(name in geography["countries_excerpt"] for name in geography["countries"])
        else:
            assert geography["countries_excerpt"] is None
    assert with_countries == 17


def test_every_plain_sentence_names_the_excerpts_it_was_built_from(explained):
    for footnote_id, explanation in explained.items():
        lines = explanation["plain_language"]
        assert lines[0]["text"] == f"Type of clause: {CLAUSE_TYPES[footnote_id][0]}."
        for line in lines:
            assert line["text"].endswith(".") and line["derived_from"], (footnote_id, line["text"])


def test_output_is_deterministic_and_carries_the_legal_notice(corpus, explained):
    footnote_id = "5.432B"
    again = explain(
        corpus["footnotes"][footnote_id], corpus["rows"][footnote_id], corpus["ids"], corpus["boundary"]
    )
    assert json.dumps(again, sort_keys=True) == json.dumps(explained[footnote_id], sort_keys=True)
    assert all("not legal or regulatory advice" in e["not_legal_advice"] for e in explained.values())
    assert all(e["verbatim_text"] == corpus["footnotes"][i].verbatim_text for i, e in explained.items())


# --------------------------------------------------------------------------------------
# Facts checked by eye in the treaty text
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("footnote_id", PFD_FOOTNOTES)
def test_power_flux_density_limit_is_extracted_with_all_its_parts(explained, footnote_id):
    (limit,) = conditions(explained[footnote_id], "pfd_limit")
    assert limit["limit_value"] == -154.5 and limit["limit_unit"] == "dB(W/(m² · 4 kHz))"
    assert limit["reference_bandwidth"] == "4 kHz" and limit["height_above_ground_m"] == 3
    assert limit["max_percent_of_time"] == 20 and limit["location"] == BORDER
    assert (
        limit["applies_before"].startswith("an administration")
        and "brings into use" in limit["applies_before"]
    )
    assert "−154.5 dB(W/(m² · 4 kHz)) for more than 20% of" in limit["excerpt"]


def test_5430a_agreement_coordination_identification_and_protection_ceiling(explained):
    e = explained["5.430A"]
    assert e["binding_scope"]["frequency_bands"] == [
        {"excerpt": "3 400-3 600 MHz", "start_mhz": 3400.0, "end_mhz": 3600.0, "in_corpus_slice": True}
    ]
    assert conditions(e, "agreement") == [
        {
            "type": "agreement",
            "provision": "9.21",
            "excerpt": "is subject to agreement obtained under No. 9.21",
        }
    ]
    (coordination,) = conditions(e, "coordination_provisions")
    assert coordination["provisions"] == ["9.17", "9.18"]
    (ceiling,) = conditions(e, "protection_ceiling")
    assert (ceiling["table"], ceiling["table_edition"], ceiling["protection_from"]) == (
        "21-4",
        "2004",
        "space stations",
    )
    assert [s["type"] for s in e["binding_scope"]["statements"]] == [
        "allocation_reference", "imt_identification", "identification_effect",
    ]  # fmt: skip
    assert statements(e, "identification_effect")[0]["establishes_priority"] is False
    assert [c["type"] for c in e["technical_conditions"]] == [
        "agreement", "coordination_provisions", "pfd_limit", "limit_exception", "verification_procedure",
        "verification_on_disagreement", "protection_ceiling",
    ]  # fmt: skip
    assert services(e) == {
        ("mobile, except aeronautical mobile", "allocation_referenced", None),
        ("mobile", "constrained", None),
    }
    # The text names no place: the Region comes from the Table row the footnote is attached to.
    geography = e["geographic_applicability"]
    assert geography["regions"] == [] and geography["countries"] == [] and "note" in geography
    assert geography["table_rows"] == [
        {"anchor": "RR Art.5 3400-3600 MHz R1", "region": "1", "attached_to": "service",
         "service": "MOBILE except aeronautical mobile"},
    ]  # fmt: skip
    assert e["cited_anchors"] == [
        {"anchor": "RR 5.430A", "kind": "this_footnote", "in_corpus": True, "source_page": "RR5-93"},
        {"anchor": "RR Art.5 3400-3600 MHz R1", "kind": "allocation_row", "in_corpus": True},
        {"anchor": "RR 9.21", "kind": "provision", **OUTSIDE, "excerpt": "No. 9.21"},
        {"anchor": "RR 9.17", "kind": "provision", **OUTSIDE, "excerpt": "Nos. 9.17 and 9.18"},
        {"anchor": "RR 9.18", "kind": "provision", **OUTSIDE, "excerpt": "Nos. 9.17 and 9.18"},
        {"anchor": "RR Table 21-4", "kind": "table", **OUTSIDE, "edition_cited": "2004",
         "excerpt": "Table 21-4 of the Radio Regulations (Edition of 2004)"},
    ]  # fmt: skip
    assert e["binding_scope"]["binding_terms"] == [
        {"term": "shall not", "occurrences": 1}, {"term": "shall", "occurrences": 4},
        {"term": "may", "occurrences": 1}, {"term": "subject to", "occurrences": 1},
    ]  # fmt: skip
    assert {
        "text": "Before an administration brings into use a (base or mobile) station of the mobile service in this"
        " frequency band, it must ensure that the power flux-density produced at 3 m above ground does not exceed"
        " −154.5 dB(W/(m² · 4 kHz)) for more than 20% of the time at the border of the territory of any other"
        " administration.",
        "derived_from": [conditions(e, "pfd_limit")[0]["excerpt"]],
    } in e["plain_language"]


def test_5431b_is_a_region_2_identification_with_agreement_before_use(explained):
    e = explained["5.431B"]
    assert e["geographic_applicability"]["regions"] == [
        {"regions": ["2"], "scope": "clause", "excerpt": "In Region 2"}
    ]
    assert {row["region"] for row in e["geographic_applicability"]["table_rows"]} == {"2"}
    (identification,) = statements(e, "imt_identification")
    assert identification["band"] == "3 400-3 600 MHz"
    assert identification["qualifier"] == "use by administrations wishing to implement"
    (agreement,) = conditions(e, "agreement")
    assert (agreement["provision"], agreement["with_whom"]) == ("9.21", "other administrations")
    assert (
        agreement["applies_before"]
        == "an administration brings into use a base or mobile station of an IMT system"
    )
    (ceiling,) = conditions(e, "protection_ceiling")
    assert (
        ceiling["subject"]
        == "Stations of the mobile service, including IMT systems, in the frequency band 3 400-3 600 MHz"
    )


def test_5429_additional_allocation_and_the_countries_that_cannot_claim_protection(explained):
    e = explained["5.429"]
    (allocation,) = statements(e, "allocation")
    assert (allocation["band"], allocation["services"], allocation["category"], allocation["also"]) == (
        "3 300-3 400 MHz", "fixed and mobile services", "primary", True,
    )  # fmt: skip
    assert len(e["geographic_applicability"]["countries"]) == 43
    assert e["geographic_applicability"]["countries_excerpt"].startswith(
        "in Saudi Arabia, Bahrain, Bangladesh"
    )
    assert e["geographic_applicability"]["countries_excerpt"].endswith("Viet Nam and Yemen")
    assert e["geographic_applicability"]["page_note"].startswith("Pursuant to Resolution 99")
    (claim,) = conditions(e, "no_protection_claim")
    assert claim["subject"] == "Mongolia, New Zealand and the countries bordering the Mediterranean"
    assert (claim["for_services"], claim["protected"]) == (
        "their fixed and mobile services",
        "radiolocation service",
    )
    assert services(e) == {
        ("fixed", "allocated", "primary"), ("mobile", "allocated", "primary"),
        ("fixed", "constrained", None), ("mobile", "constrained", None), ("radiolocation", "protected", None),
    }  # fmt: skip
    texts = [line["text"] for line in e["plain_language"]]
    assert (
        "The band 3 300-3 400 MHz is also allocated to the fixed and mobile services on a primary basis."
        in texts
    )
    assert "Named in the text: 43 countries or territories." in texts


def test_5432_states_a_primary_category_and_cites_a_provision_outside_the_corpus(explained):
    e = explained["5.432"]
    assert e["binding_scope"]["clause_types"] == [
        {"value": "Different category of service", "excerpt": "Different category of service:"}
    ]
    (reference,) = statements(e, "allocation_reference")
    assert (reference["refers_to"], reference["band"], reference["stated_category"]) == (
        "allocation",
        "3 400-3 500 MHz",
        "primary",
    )
    assert services(e) == {("mobile, except aeronautical mobile", "allocated", "primary")}
    assert e["geographic_applicability"]["countries"] == [
        "Korea (Rep. of)",
        "Japan",
        "Pakistan",
        "Dem. People’s Rep. of Korea",
    ]
    assert e["cited_anchors"][-1] == {
        "anchor": "RR 5.33",
        "kind": "provision",
        **OUTSIDE,
        "excerpt": "No. 5.33",
    }
    assert e["technical_conditions"] == []


def test_5433a_lists_15_countries_for_3500_3600(explained):
    e = explained["5.433A"]
    geography = e["geographic_applicability"]
    assert len(geography["countries"]) == 15 and geography["regions"] == []
    assert "French overseas communities of Region 3" in geography["countries"]  # a name, not a Region scope
    assert [band["excerpt"] for band in e["binding_scope"]["frequency_bands"]] == ["3 500-3 600 MHz"]
    assert geography["table_rows"][0]["anchor"] == "RR Art.5 3500-3600 MHz R3"
    assert statements(e, "imt_identification")[0]["band"] == "3 500-3 600 MHz"


def test_5434a_conditional_agreement_and_the_services_the_limit_protects(explained):
    e = explained["5.434A"]
    (agreement,) = conditions(e, "agreement")
    assert agreement["condition"] == "if the power flux-density (pfd) limit below is exceeded"
    (limit,) = conditions(e, "pfd_limit")
    assert limit["protects"] == "stations in the fixed and fixed-satellite services"
    assert limit["applies_before"].startswith(
        "an administration in Region 1 brings into use a station in the mobile service"
    )
    (ceiling,) = conditions(e, "protection_ceiling")
    assert ceiling["table"] == "21-4" and "table_edition" not in ceiling  # this footnote prints no edition
    assert e["geographic_applicability"]["regions"] == [
        {"regions": ["1"], "scope": "clause", "excerpt": "in Region 1"}
    ]
    assert services(e) == {
        ("mobile, except aeronautical mobile", "allocation_referenced", "primary"), ("mobile", "constrained", None),
        ("fixed", "protected", None), ("fixed-satellite", "protected", None),
    }  # fmt: skip


def test_5435_excludes_radiolocation_in_japan(explained):
    e = explained["5.435"]
    assert e["technical_conditions"] == [
        {"type": "service_exclusion", "services": "radiolocation service", "band": "3 620-3 700 MHz",
         "excerpt": "in the band 3 620-3 700 MHz, the radiolocation service is excluded"},
    ]  # fmt: skip
    assert e["geographic_applicability"]["countries"] == ["Japan"]
    assert e["geographic_applicability"]["countries_excerpt"] == "In Japan"
    assert services(e) == {("radiolocation", "excluded", None)}
    assert [line["text"] for line in e["plain_language"]] == [
        "Type of clause: Use restriction.",
        "Named in the text: Japan.",
        "Frequency bands named: 3 620-3 700 MHz.",
        "In the band 3 620-3 700 MHz, the radiolocation service is excluded.",
    ]


def test_5149_urges_protection_of_radio_astronomy_in_49_bands(explained):
    e = explained["5.149"]
    bands = e["binding_scope"]["frequency_bands"]
    assert len(bands) == 49
    assert bands[0] == {
        "excerpt": "13 360-13 410 kHz",
        "start_mhz": 13.36,
        "end_mhz": 13.41,
        "in_corpus_slice": False,
    }
    assert bands[-1]["excerpt"] == "252-275 GHz" and bands[-1]["end_mhz"] == 275000.0
    assert [b["excerpt"] for b in bands if b["in_corpus_slice"]] == ["3 332-3 339 MHz", "3 345.8-3 352.5 MHz"]
    assert bands[3] == {
        "excerpt": "73-74.6 MHz in Regions 1 and 3", "start_mhz": 73.0, "end_mhz": 74.6,
        "in_corpus_slice": False, "regions": ["1", "3"],
    }  # fmt: skip
    (duty,) = conditions(e, "protection_duty")
    assert (duty["modality"], duty["addressee"], duty["protected"]) == (
        "are urged to",
        "administrations",
        "radio astronomy service",
    )
    assert statements(e, "assignment_context")[0]["bands_listed"] == 49
    regions = e["geographic_applicability"]["regions"]
    assert len(regions) == 4 and {r["scope"] for r in regions} == {"band"}
    assert e["binding_scope"]["binding_terms"] == [{"term": "are urged to", "occurrences": 1}]
    assert cited(e, "provision") == ["RR 4.5", "RR 4.6"] and cited(e, "article") == ["RR Article 29"]
    assert {r["region"] for r in e["geographic_applicability"]["table_rows"]} == {"1", "2", "3"}


def test_other_phrasings_deadline_reference_direction_and_band_scoped_region(explained):
    (deadline,) = conditions(explained["5.433"], "deadline")
    assert (deadline["by_year"], deadline["modality"], deadline["action"]) == (
        1985,
        "are urged to",
        "cease operations",
    )
    assert conditions(explained["5.433"], "protection_duty")[0]["modality"] == "shall"

    (by_reference,) = conditions(explained["5.433B"], "conditions_by_reference")
    assert by_reference["provision"] == "5.434A"
    assert {
        "anchor": "RR 5.434A",
        "kind": "footnote",
        "in_corpus": True,
        "excerpt": "No. 5.434A",
    } in explained["5.433B"]["cited_anchors"]

    (direction,) = conditions(explained["5.282"], "direction_limit")
    assert (direction["direction"], direction["bands"]) == (
        "Earth-to-space",
        "1 260-1 270 MHz and 5 650-5 670 MHz",
    )
    in_slice = [b for b in explained["5.282"]["binding_scope"]["frequency_bands"] if b["in_corpus_slice"]]
    assert in_slice == [
        {"excerpt": "3 400-3 410 MHz (in Regions 2 and 3 only)", "start_mhz": 3400.0, "end_mhz": 3410.0,
         "in_corpus_slice": True, "regions": ["2", "3"]},
    ]  # fmt: skip

    geography = explained["5.429G"]["geographic_applicability"]
    assert geography["regions"] == [
        {"regions": ["2"], "scope": "band", "excerpt": "3 300-3 400 MHz in Region 2"}
    ]
    assert "note" not in geography

    (resolution,) = conditions(explained["5.429B"], "resolution_compliance")
    assert resolution["resolution"] == "223 (Rev.WRC-23)"
    assert cited(explained["5.429B"], "resolution") == ["Resolution 223 (Rev.WRC-23)"]
    assert (
        explained["5.429B"]["geographic_applicability"]["regions"][0]["excerpt"]
        == "In the following countries of Region 1"
    )

    (neighbours,) = [c for c in conditions(explained["5.434"], "agreement") if "provision" not in c]
    assert neighbours["with_whom"] == "neighbouring countries"
    assert neighbours["purpose"] == "ensure the protection of the fixed-satellite service (space-to-Earth)"
    assert explained["5.434"]["affected_services"] == [
        {"service": "fixed-satellite", "role": "protected", "category": None, "direction": "space-to-Earth",
         "excerpt": "fixed-satellite service (space-to-Earth)"},
    ]  # fmt: skip


# --------------------------------------------------------------------------------------
# Wording the rules do not know
# --------------------------------------------------------------------------------------


def synthetic(text: str, wrc_tag: str | None = None) -> Footnote:
    return Footnote(
        footnote_id="5.999", verbatim_text=text, countries=(), cross_refs={}, edition="2024",
        source_page="RR5-0", pdf_page=None, wrc_tag=wrc_tag, lead_in=None, page_note=None,
    )  # fmt: skip


def test_unknown_wording_is_reported_and_not_interpreted(corpus):
    text = "In Region 1, the band 3 300-3 400 MHz may be shared with lunar relays under Nos. 5.28 to 5.31. (WRC-23)"
    e = explain(synthetic(text, "WRC-23"), [], corpus["ids"], corpus["boundary"])
    assert e["binding_scope"]["clause_type"] == "Other"
    assert (
        e["binding_scope"]["statements"] == []
        and e["technical_conditions"] == []
        and e["affected_services"] == []
    )
    assert e["unparsed_text"] == [
        {
            "sentence": text.removesuffix(" (WRC-23)"),
            "unrecognised": ["may be shared with lunar relays under", "5.31"],
        }
    ]
    # What the entity rules do recognise is still reported, each with its excerpt.
    assert e["geographic_applicability"]["regions"] == [
        {"regions": ["1"], "scope": "clause", "excerpt": "In Region 1"}
    ]
    assert [b["excerpt"] for b in e["binding_scope"]["frequency_bands"]] == ["3 300-3 400 MHz"]
    assert cited(e, "provision") == ["RR 5.28"]
    assert [line["text"] for line in e["plain_language"]] == [
        "Type of clause: Other.", "Names Region 1.", "Frequency bands named: 3 300-3 400 MHz.",
    ]  # fmt: skip


def test_a_half_recognised_sentence_reports_the_other_half(corpus):
    text = (
        "In Region 2, the frequency band 3 300-3 400 MHz is also allocated to the fixed service on a primary basis"
        " and its stations shall display a blue light."
    )
    e = explain(synthetic(text), [], corpus["ids"], corpus["boundary"])
    assert [s["type"] for s in e["binding_scope"]["statements"]] == ["allocation"]
    assert e["unparsed_text"] == [
        {"sentence": text, "unrecognised": ["its stations shall display a blue light"]}
    ]


def test_abbreviations_do_not_end_a_sentence(corpus):
    text = (
        "In the Dem. Rep. of the Congo, the frequency band 3 300-3 400 MHz is identified for International Mobile"
        " Telecommunications (IMT). The conditions of No. 5.434A shall apply."
    )
    footnote = Footnote(
        footnote_id="5.999", verbatim_text=text, countries=("Dem. Rep. of the Congo",), cross_refs={}, edition="2024",
        source_page="RR5-0", pdf_page=None, wrc_tag=None, lead_in=None, page_note=None,
    )  # fmt: skip
    e = explain(footnote, [], corpus["ids"], corpus["boundary"])
    assert e["unparsed_text"] == []
    assert e["geographic_applicability"]["countries_excerpt"] == "In the Dem. Rep. of the Congo"
    assert [c["type"] for c in e["technical_conditions"]] == ["conditions_by_reference"]
