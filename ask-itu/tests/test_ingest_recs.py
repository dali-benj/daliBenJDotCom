"""Unit tests for the Recommendation parsers (REQ-FN-305). Lines are copied from the corpus
PDFs, including the errors of the published documents; no PDF is needed."""

from __future__ import annotations

import pytest

from ingest.rec_common import INFORMATIVE, NORMATIVE, Citation
from ingest.rec_itur import (
    ITU_R_CITATION_RE,
    excerpt_around,
    extract_itu_r,
    find_citations,
    label_sections,
    ref_type_for,
    section_label,
)
from ingest.rec_itut import (
    body_lines,
    classify_reference,
    extract_itu_t,
    find_heading,
    parse_definition,
    parse_definitions,
    parse_reference_entries,
    reference_key_to_doc_id,
)


def reference(entry: str, ref_type: str = NORMATIVE) -> Citation:
    key, body = entry[1:].split("] ", 1)
    section = "clause 2" if ref_type == NORMATIVE else "Bibliography"
    return classify_reference(key, body, ref_type, section, 7, entry)


# ---- ITU-T reference entries -----------------------------------------------------------


def test_standard_itu_t_entry() -> None:
    c = reference(
        "[ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of "
        "network softwarization for IMT-2020."
    )
    assert (c.target_key, c.target_kind, c.year, c.revision, c.component) == (
        "ITU-T Y.3150", "recommendation", "2018", None, None,
    )  # fmt: skip
    assert c.title == "High-level technical characteristics of network softwarization for IMT-2020"
    assert c.flags == ()


def test_itu_r_entry_carries_revision_and_year() -> None:
    c = reference(
        "[b-ITU-R M.1457] Recommendation ITU-R M.1457-13 (2017), Detailed specifications of the terrestrial "
        "radio interfaces of International Mobile Telecommunications- 2000 (IMT-2000).",
        INFORMATIVE,
    )
    assert (c.target_key, c.revision, c.year, c.ref_type) == ("ITU-R M.1457", "M.1457-13", "2017", INFORMATIVE)


def test_corrigendum_is_a_component_of_the_base_year() -> None:
    c = reference(
        "[ITU-T Y.3100 C1] Recommendation ITU-T Y.3100 (2017) Corrigendum 1 (2018), Terms and definitions "
        "for IMT-2020 network."
    )
    assert (c.target_key, c.year, c.component) == ("ITU-T Y.3100", "2017", "Cor.1")
    assert c.title == "Terms and definitions for IMT-2020 network"


def test_report_entry_is_not_the_recommendation_of_the_same_number() -> None:
    c = reference(
        "[ITU-R M.2410] Report ITU-R M.2410-0 (2017), Minimum requirements related to technical performance "
        "for IMT-2020 radio interface(s)."
    )
    assert (c.target_key, c.target_kind, c.revision) == ("ITU-R Report M.2410", "report", "M.2410-0")


def test_source_error_body_without_sector() -> None:
    """Y.3111 clause 2 omits "ITU-R" in the body."""
    c = reference(
        "[ITU-R M.2083-0] Recommendation M.2083-0 (2015), IMT Vision \u2013 Framework and overall objectives "
        "of the future development of IMT for 2020 and beyond."
    )
    assert (c.target_key, c.revision, c.year) == ("ITU-R M.2083", "M.2083-0", "2015")
    assert c.flags == ("body names no sector",)


def test_source_error_key_and_body_disagree() -> None:
    """Y.3111 Bibliography: identity from the key (Y.110), edition from the body (1998)."""
    c = reference(
        "[b-ITU-T Y.110] Recommendation ITU-T Y.101 (1998), Global Information Infrastructure principles "
        "and framework architecture.",
        INFORMATIVE,
    )
    assert (c.target_key, c.year) == ("ITU-T Y.110", "1998")
    assert c.flags == ("key and body name different documents (body: ITU-T Y.101)",)


@pytest.mark.parametrize(
    ("entry", "key_id"),
    [
        ("[b-ITU-T Y.2016] Recommendation ITU-T Y.4406/Y.2016 (2009), Functional requirements.", "ITU-T Y.2016"),
        ("[ITU-T Y.4406] Recommendation ITU-T Y.4406/Y.2016 (2009), Functional requirements.", "ITU-T Y.4406"),
        ("[ITU-T P.10] Recommendation ITU-T P.10/G.100 (2017), Vocabulary for performance.", "ITU-T P.10"),
    ],
)
def test_dual_numbered_entries_keep_the_key_identity(entry: str, key_id: str) -> None:
    """The manifest alias index maps "ITU-T Y.2016" to "ITU-T Y.4406"; the parser only flags the dual number."""
    c = reference(entry)
    assert c.target_key == key_id
    assert len(c.flags) == 1 and c.flags[0].startswith("dual-numbered")
    assert c.year in ("2009", "2017")


@pytest.mark.parametrize(
    ("entry", "target", "year", "flags"),
    [
        (
            "[b-ETSI GS NFV-IFA 005] ETSI GS NFV-IFA 005 V3.4.1 (202016), Network functions virtualisation (NFV) release 3.",
            "ETSI GS NFV-IFA 005", None, ("malformed year",),
        ),
        ("[b-3GPP TS 22.261] 3GPP TS 22.261(2018), 3rd Generation Partnership Project.", "3GPP TS 22.261", "2018", ()),
        ("[b-3GPP TS 23.501] 3GPP TS 23.501 V15.0.0 (2018-07), System architecture.", "3GPP TS 23.501", "2018", ()),
        ("[b-ITU-T Y-Sup.44] ITU-T Y-series Recommendations \u2013 Supplement 44 (2017), Standardization.", "ITU-T Y-Sup.44", "2017", ()),
        ("[b-OpenConfig] http://www.openconfig.net/", "OpenConfig", None, ()),
    ],
)  # fmt: skip
def test_external_entries(entry: str, target: str, year: str | None, flags: tuple[str, ...]) -> None:
    c = reference(entry, INFORMATIVE)
    assert (c.target_key, c.target_kind, c.year, c.flags) == (target, "external", year, flags)


def test_reference_key_to_doc_id() -> None:
    assert reference_key_to_doc_id("b-ITU-R M.2083-0") == "ITU-R M.2083"
    assert reference_key_to_doc_id("ITU-T Y.3100 C1") == "ITU-T Y.3100"
    assert reference_key_to_doc_id("b-RFC 6020") == "RFC 6020"


def test_entries_are_joined_across_wrapped_lines_and_pages() -> None:
    lines = [
        (7, "The following ITU-T Recommendations and other references contain provisions which,"),
        (7, "[ITU-T Y.3110]"),
        (7, "Recommendation ITU-T Y.3110 (2017), IMT-2020 network management and"),
        (8, "orchestration requirements."),
        (8, "[ITU-T Y.3111]"),
        (8, "Recommendation ITU-T Y.3111 (2017), IMT-2020 network management and orchestration framework."),
    ]
    first, second = parse_reference_entries(lines, NORMATIVE, "clause 2")
    assert first.excerpt == (
        "[ITU-T Y.3110] Recommendation ITU-T Y.3110 (2017), IMT-2020 network management and orchestration requirements."
    )
    assert (first.page, second.page, second.target_key) == (7, 8, "ITU-T Y.3111")


# ---- ITU-T document structure ----------------------------------------------------------


def test_headings_on_two_lines_or_one() -> None:
    lines = [(7, "1"), (7, "Scope"), (7, "2"), (7, "References"), (7, "text"), (7, "3 Definitions"), (8, "3.1")]
    assert find_heading(lines, "2", r"References") == (2, 4)
    assert find_heading(lines, "3", r"(?:Terms and )?[Dd]efinitions?", 4) == (5, 6)
    assert find_heading(lines, "4", r"Abbreviations(?: and acronyms)?") is None


def test_body_lines_skip_contents_pages_footers_and_back_cover() -> None:
    pages = [
        ["Recommendation ITU-T Y.3101", "Requirements of the IMT-2020 network"],
        ["1 Scope ........ 1", "2 References ........ 1", "3 Definitions ........ 1"],
        ["Rec. ITU-T Y.3101 (01/2018)", "1", "2", "References", "[ITU-T Y.3100]", "Recommendation ITU-T Y.3100 (2017), Terms."],
        ["Bibliography", "[b-Ryu]", "http://osrg.github.io/ryu/", "Printed in Switzerland", "Geneva, 2018"],
        ["SERIES OF ITU-T RECOMMENDATIONS", "Series Y Global information infrastructure"],
        ["never read"],
    ]
    lines = body_lines(pages)
    assert (3, "2") in lines and (3, "References") in lines  # the clause number survives footer removal
    assert all(page != 2 for page, _ in lines)
    assert [line for _page, line in lines][-3:] == ["Bibliography", "[b-Ryu]", "http://osrg.github.io/ryu/"]


def test_extract_itu_t_end_to_end_on_a_small_document() -> None:
    lines = [
        (7, "2"), (7, "References"),
        (7, "[ITU-T Y.3100]"), (7, "Recommendation ITU-T Y.3100 (2017), Terms and definitions for IMT-2020 network."),
        (7, "3"), (7, "Definitions"),
        (7, "3.1"), (7, "Terms defined elsewhere"),
        (7, "This Recommendation uses the following terms defined elsewhere:"),
        (7, "3.1.1"), (7, "backhaul [ITU-T Y.3100]: A network path between base station systems and a core network."),
        (7, "3.2"), (7, "Terms defined in this Recommendation"), (7, "None."),
        (8, "4"), (8, "Abbreviations and acronyms"),
        (8, "As described in [b-ITU-T Y.3011], virtual resources ..."),
        (20, "Bibliography"),
        (20, "[b-ITU-T Y.3011]"), (20, "Recommendation ITU-T Y.3011 (2012), Framework of network virtualization for future networks."),
    ]  # fmt: skip
    result = extract_itu_t(lines)
    assert [(c.target_key, c.ref_type, c.section, c.page) for c in result.citations] == [
        ("ITU-T Y.3100", NORMATIVE, "clause 2", 7),
        ("ITU-T Y.3011", INFORMATIVE, "Bibliography", 20),
    ]
    assert [(d.term, d.clause_ref, d.source_key) for d in result.definitions] == [("backhaul", "3.1.1", "ITU-T Y.3100")]
    assert result.definitions[0].text == "A network path between base station systems and a core network."
    assert result.flags == []


def test_missing_clause_headings_are_flagged() -> None:
    result = extract_itu_t([(1, "Some text without clause headings")])
    assert len(result.flags) == 3 and not result.citations and not result.definitions


# ---- ITU-T definitions -----------------------------------------------------------------


def test_definition_with_source_key_and_notes() -> None:
    d = parse_definition(
        "3.1.4",
        "fixed mobile convergence [b-ITU-T Y.3100]: In the context of IMT-2020, the capabilities that provide "
        "services and applications to end users. NOTE \u2013 Capabilities are independent of the access technology.",
        7,
    )
    assert (d.term, d.term_normalized, d.source_key, d.based_on, d.page) == (
        "fixed mobile convergence", "fixed mobile convergence", "b-ITU-T Y.3100", None, 7,
    )  # fmt: skip
    assert d.text == "In the context of IMT-2020, the capabilities that provide services and applications to end users."


@pytest.mark.parametrize(
    "text",
    [
        "IMT-2020: (Based on [ITU-R M.2083-0]) Systems, system components, and related aspects that support to "
        "provide far more enhanced capabilities than those described in [b-ITU-R M.1645].",
        "IMT-2020 (Based on [ITU-R M.2083-0]): Systems, system components, and related aspects that support to "
        "provide far more enhanced capabilities than those described in [b-ITU-R M.1645].",
    ],
)
def test_based_on_before_or_after_the_colon(text: str) -> None:
    d = parse_definition("3.2.6", text, 9)
    assert (d.term, d.term_normalized, d.source_key, d.based_on) == ("IMT-2020", "imt-2020", None, "ITU-R M.2083-0")
    assert d.text.startswith("Systems, system components, and related aspects that support to provide")


def test_abbreviation_is_kept_in_the_display_term_only() -> None:
    d = parse_definition("3.1.5", "network function (NF) [ITU-T Y.3100]: In the context of IMT-2020, a processing function in a network.", 8)
    assert (d.term, d.term_normalized, d.source_key) == ("network function (NF)", "network function", "ITU-T Y.3100")


def test_source_error_missing_opening_bracket_is_tolerated_and_flagged() -> None:
    """Y.3131 3.1.6 prints "mobile network b-ITU-T Q.1762]:"."""
    lines = [(8, "3.1.6"), (8, "mobile network b-ITU-T Q.1762]: A network that provides wireless access to its services.")]
    definitions, flags = parse_definitions(lines)
    assert (definitions[0].term, definitions[0].source_key) == ("mobile network", "b-ITU-T Q.1762")
    assert flags == ["clause 3.1.6: source key printed without its opening bracket"]


def test_subclause_heading_ends_the_previous_definition() -> None:
    lines = [
        (8, "3.1.10 network softwarization [ITU-T Y.3100]: An overall approach for designing networks."),
        (8, "3.2"),
        (8, "Terms defined in this Recommendation"),
        (8, "This Recommendation defines the following term:"),
        (8, "3.2.1"),
        (8, "slice (Based on [ITU-T Y.3100]): A logical"),
        (9, "network."),
        (9, "no colon here"),
    ]
    definitions, flags = parse_definitions(lines)
    assert [(d.clause_ref, d.text) for d in definitions] == [
        ("3.1.10", "An overall approach for designing networks."),
        ("3.2.1", "A logical network. no colon here"),
    ]
    assert flags == []


def test_unparsed_definition_is_flagged_not_dropped_silently() -> None:
    definitions, flags = parse_definitions([(8, "3.1.1"), (8, "a line without the term separator")])
    assert definitions == [] and flags == ["clause 3.1.1: definition not parsed"]


# ---- ITU-R citations -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see Recommendation ITU-R M.1645.", [("M", "1645", "")]),  # the full stop ends the sentence
        ("Recommendation ITU-R SM.329-10, \u00a7 4.1", [("SM", "329", "10")]),
        ("Report ITU-R M.2039-3, note (27)", [("M", "2039", "3")]),
        ("Rec.  ITU-R  M.2083-0", [("M", "2083", "0")]),
        ("FIGURE 3 M.2083-01", []),  # no "ITU-R" prefix: a figure label
        ("https://www.itu.int/rec/R-REC-M.2012-7-202602-I", []),
        ("ITU-R M.2150.1 is not a document", []),
    ],
)
def test_itu_r_citation_regex(text: str, expected: list[tuple[str, str, str]]) -> None:
    assert ITU_R_CITATION_RE.findall(text) == expected


def test_document_kind_holds_across_an_enumeration() -> None:
    text = (
        "radio interface specifications (i.e. Recommendations ITU-R M.1457 for IMT-2000, ITU-R M.2012 for "
        "IMT-Advanced and ITU-R M.2150 for IMT-2020, respectively) and Reports ITU-R M.2292 and ITU-R M.2320."
    )
    found = find_citations(text, "considering", 4)
    assert [(c.target_key, c.target_kind) for c, _ in found] == [
        ("ITU-R M.1457", "recommendation"),
        ("ITU-R M.2012", "recommendation"),
        ("ITU-R M.2150", "recommendation"),
        ("ITU-R Report M.2292", "report"),
        ("ITU-R Report M.2320", "report"),
    ]
    assert [inferred for _, inferred in found] == [False, False, True, False, False]  # "for IMT-Advanced and" breaks the list


def test_questions_and_resolutions_are_not_graph_nodes() -> None:
    assert find_citations("in response to Question ITU-R 229/5 and Resolution ITU-R 56", "considering", 3) == []
    assert find_citations("Resolution ITU-R M.1036 is not a citation of a Recommendation", "noting", 3) == []


def test_itu_t_citation_inside_an_itu_r_document() -> None:
    [(citation, inferred)] = find_citations("as defined in Recommendation ITU-T Y.4600.", "annex 1", 12)
    assert (citation.target_key, citation.ref_type, citation.section, inferred) == (
        "ITU-T Y.4600", NORMATIVE, "Annex 1", False,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("section", "ref_type", "label"),
    [
        ("recommends", NORMATIVE, "recommends"),
        ("annex 2", NORMATIVE, "Annex 2"),
        ("attachment 1", NORMATIVE, "Attachment 1"),
        ("annex", NORMATIVE, "Annex"),
        ("related", INFORMATIVE, "Related documents"),
        ("front", INFORMATIVE, "Front matter"),
        ("considering further", INFORMATIVE, "considering further"),
        ("recognizing", INFORMATIVE, "recognizing"),
        ("noting", INFORMATIVE, "noting"),
        ("footnote", INFORMATIVE, "Footnote"),
    ],
)
def test_section_classification_rule(section: str, ref_type: str, label: str) -> None:
    assert ref_type_for(section) == ref_type
    assert section_label(section) == label


M2012_PAGES = [
    (3, [
        "Rec.  ITU-R  M.2012-7",
        "RECOMMENDATION  ITU-R  M.2012-7",
        "Scope",
        "This Recommendation identifies the terrestrial radio interface technologies of IMT-Advanced.",
        "Related ITU Recommendations and Reports",
        "Recommendation ITU-R M.1645 \u2013 Framework and overall objectives",
        "Report ITU-R M.2134 \u2013 Requirements related to technical performance",
        "The ITU Radiocommunication Assembly,",
        "considering",
        "a) that Recommendation ITU-R",
        "M.1457 covers IMT-2000;",
        "recommends",
        "that the specifications in Annex 1 should be used, see also Recommendation ITU-R M.2012;",
        "_______________",
        "3 Data rates sourced from Recommendation ITU-R M.1645.",
    ]),
    (4, [
        "Rec.  ITU-R  M.2012-7",
        "Annex 1",
        "TABLE OF CONTENTS",
        "1 Introduction ........................ 5",
        "5",
        "Operation in the same frequency is possible.",
        "NR is not part of this Recommendation, and its description is contained in Recommendation ITU-R M.2150-2, Annex 1, \u00a7 1.1. Channel-dependent scheduling is supported.",
        "The next release is described in Recommendation ITU-R M.2150-3, Annex 1, section 1.2.",
        "See also Recommendation ITU-R M.2150-2 again.",
    ]),
]  # fmt: skip


def test_sections_footnotes_and_contents_lines() -> None:
    labelled = label_sections(M2012_PAGES)
    sections = {line: section for _page, section, line in labelled}
    assert sections["RECOMMENDATION ITU-R M.2012-7"] == "front"
    assert sections["Report ITU-R M.2134 \u2013 Requirements related to technical performance"] == "related"
    assert sections["M.1457 covers IMT-2000;"] == "considering"
    assert sections["3 Data rates sourced from Recommendation ITU-R M.1645."] == "footnote"  # not "recommends"
    assert sections["See also Recommendation ITU-R M.2150-2 again."] == "annex 1"
    assert not any("....." in line or line in ("5", "Rec. ITU-R M.2012-7") for _p, _s, line in labelled)


def test_extract_itu_r_dedupes_and_skips_self_references() -> None:
    result = extract_itu_r(label_sections(M2012_PAGES), "ITU-R M.2012")
    edges = [(c.target_key, c.revision, c.ref_type, c.section, c.page) for c in result.citations]
    assert edges == [
        ("ITU-R M.1645", None, INFORMATIVE, "Related documents", 3),  # first occurrence wins over the footnote
        ("ITU-R Report M.2134", None, INFORMATIVE, "Related documents", 3),
        ("ITU-R M.1457", None, INFORMATIVE, "considering", 3),  # wrapped across two lines
        ("ITU-R M.2150", "M.2150-2", NORMATIVE, "Annex 1", 4),
        ("ITU-R M.2150", "M.2150-3", NORMATIVE, "Annex 1", 4),
    ]
    assert result.citations[3].excerpt == (
        "NR is not part of this Recommendation, and its description is contained in "
        "Recommendation ITU-R M.2150-2, Annex 1, \u00a7 1.1."
    )
    assert result.flags == []


def test_excerpt_does_not_cut_at_abbreviations() -> None:
    text = "Earlier sentence. As shown in Rec. ITU-R M.1457 and ITU-R M.2012, the values apply. Later sentence."
    start = text.index("ITU-R M.2012")
    assert excerpt_around(text, start, start + 12) == "As shown in Rec. ITU-R M.1457 and ITU-R M.2012, the values apply."
