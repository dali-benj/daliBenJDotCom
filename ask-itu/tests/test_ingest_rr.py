"""Unit tests for the Radio Regulations text rules (REQ-FN-305). Samples are taken from the
2024 edition, Volume 1, Article 5; no PDF is needed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingest.rr_text import (
    Service,
    Span,
    extract_countries,
    extract_cross_refs,
    footnote_sort_key,
    group_by_baseline,
    is_table_footnote,
    join_wrapped,
    line_text,
    overlaps,
    parse_band,
    parse_cell_lines,
    parse_page_heading,
    wrc_tag,
)

BODY_FONT = "TimesNewRomanPSMT"
BOLD_FONT = "TimesNewRomanPS-BoldMT"


def span(text: str, x: float = 49.7, y: float = 100.0, *, font: str = BODY_FONT, size: float = 7.02, flags: int = 0) -> Span:
    return Span(text=text, font=font, size=size, flags=flags, x=x, y=y, top=y - 6)


@pytest.fixture(scope="module")
def footnotes(fixtures_dir: Path) -> dict[str, str]:
    return json.loads((fixtures_dir / "ingest" / "rr_footnote_samples.json").read_text(encoding="utf-8"))["footnotes"]


# ---- bands -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3 400-3 600", (3400.0, 3600.0)),
        ("3 700-4 200 ", (3700.0, 4200.0)),
        ("37.5-38.25", (37.5, 38.25)),
        ("435-438", (435.0, 438.0)),
        ("RADIOLOCATION", None),
        ("5.431", None),
    ],
)
def test_parse_band(text: str, expected: tuple[float, float] | None) -> None:
    assert parse_band(text) == expected


def test_page_heading_carries_the_unit() -> None:
    assert parse_page_heading("2 700-3 600 MHz ") == (2700.0, 3600.0, "MHz")
    assert parse_page_heading("10.7-11.7 GHz") == (10.7, 11.7, "GHz")
    assert parse_page_heading("3 400-3 600") is None


def test_overlap_is_strict_at_the_slice_boundary() -> None:
    assert overlaps(3700, 4200, 3300, 3800)
    assert not overlaps(3100, 3300, 3300, 3800)  # neighbour row below the slice
    assert not overlaps(3800, 4200, 3300, 3800)  # Region 1 row above the slice


# ---- table cells -----------------------------------------------------------------------


def test_indented_footnote_line_belongs_to_the_wrapped_service() -> None:
    """Region 1, 3 600-3 800: "5.435A" sits on its own line at the wrap indent, so it is MOBILE's."""
    cell = parse_cell_lines(
        [
            (48.9, "FIXED "),
            (48.9, "FIXED-SATELLITE (space-to-Earth) "),
            (48.9, "MOBILE except aeronautical "),
            (54.9, "mobile  5.433B  5.434A 5.434B "),
            (54.9, "5.435A"),
        ]
    )
    assert cell.band_footnotes == ()
    assert cell.services[2] == Service(
        "MOBILE except aeronautical mobile", "primary", ("5.433B", "5.434A", "5.434B", "5.435A")
    )
    assert cell.problems == ()


def test_footnote_lines_at_the_cell_edge_are_band_footnotes() -> None:
    """Region 1, 3 300-3 400: two footnote-only lines at the cell's left x."""
    cell = parse_cell_lines([(49.7, "RADIOLOCATION "), (49.7, "5.149  5.429  5.429A  5.429B  "), (49.7, "5.430 ")])
    assert cell.services == (Service("RADIOLOCATION", "primary", ()),)
    assert cell.band_footnotes == ("5.149", "5.429", "5.429A", "5.429B", "5.430")


def test_category_follows_the_treaty_case_and_names_keep_it() -> None:
    cell = parse_cell_lines(
        [
            (268.1, "FIXED"),
            (268.1, "FIXED-SATELLITE (space-to-"),
            (274.1, "Earth)"),
            (268.1, "Amateur"),
            (268.1, "Mobile  5.432  5.432B"),
            (268.1, "Radiolocation  5.433"),
            (268.1, "5.282  5.432A"),
        ]
    )
    assert [(s.name, s.category) for s in cell.services] == [
        ("FIXED", "primary"),
        ("FIXED-SATELLITE (space-to-Earth)", "primary"),  # line-end hyphen joined without a space
        ("Amateur", "secondary"),
        ("Mobile", "secondary"),
        ("Radiolocation", "secondary"),
    ]
    assert cell.services[3].footnotes == ("5.432", "5.432B")
    assert cell.band_footnotes == ("5.282", "5.432A")


def test_words_after_a_footnote_number_are_reported() -> None:
    cell = parse_cell_lines([(49.7, "FIXED-SATELLITE (space-to-Earth) 5.441 (Earth-to-space) 5.484")])
    assert cell.services[0].footnotes == ("5.441", "5.484")
    assert len(cell.problems) == 1


def test_whitespace_only_spans_keep_footnote_tokens_apart() -> None:
    """Prototype bug 1: dropping the one-space span glued "5.434A5.434B" and "Radiolocation5.435"."""
    assert line_text([span("mobile  5.433B  5.434A"), span(" "), span("5.434B ")]).split() == [
        "mobile", "5.433B", "5.434A", "5.434B",
    ]  # fmt: skip
    spans = [span("Radiolocation", 158.1), span(" ", 196.0), span("5.435", 198.0)]
    lines = [(line[0].x, line_text(line)) for line in group_by_baseline(spans)]
    assert parse_cell_lines(lines).services == (Service("Radiolocation", "secondary", ("5.435",)),)


def test_baseline_grouping_orders_a_cell_top_to_bottom() -> None:
    spans = [span("Amateur", 158.9, 120.0), span("5.429G", 200.0, 110.4), span("mobile  ", 164.9, 110.0)]
    assert [line_text(line) for line in group_by_baseline(spans)] == ["mobile  5.429G", "Amateur"]


# ---- footnote text ---------------------------------------------------------------------


def test_symbol_glyphs_and_superscripts_are_normalized_inside_the_native_line() -> None:
    """Prototype bug 2: the superscript "2" and the SymbolMT middle dot stay in their line."""
    line = [
        span("exceed \u2212154.5 dB(W/(m"),
        span("2", y=96.9, size=4.57, flags=1),
        span(" "),
        span("\x98", font="SymbolMT"),
        span(" 4 kHz)) for more than 20% of time"),
    ]
    assert line_text(line) == "exceed \u2212154.5 dB(W/(m\u00b2 \u00b7 4 kHz)) for more than 20% of time"
    # Regrouping the same spans by baseline would split the superscript off, which is why
    # footnote paragraphs are read from native lines.
    assert len(group_by_baseline(line)) == 2


def test_asterisk_stays_attached_to_the_country() -> None:
    line = [span("Pakistan, Palestine"), span("*", y=96.9, size=4.57, flags=1), span(", Qatar, ")]
    assert line_text(line) == "Pakistan, Palestine*, Qatar, "


def test_header_dash_from_symbol_font() -> None:
    assert line_text([span("CHAPTER II "), span("\x10", font="SymbolMT"), span(" Frequencies")]) == (
        "CHAPTER II \u2013 Frequencies"
    )


def test_join_wrapped_keeps_real_hyphens_and_collapses_spaces() -> None:
    assert join_wrapped(["fixed-satellite (space-to-", "Earth) service.     (WRC-23)"]) == (
        "fixed-satellite (space-to-Earth) service. (WRC-23)"
    )
    assert join_wrapped(["Equatorial Guinea,", "Lesotho  and ", "", "Malawi"]) == "Equatorial Guinea, Lesotho and Malawi"
    assert join_wrapped(["frequency band 3 500-", "3 600 MHz"]) == "frequency band 3 500-3 600 MHz"


def test_wrc_tag(footnotes: dict[str, str]) -> None:
    assert wrc_tag(footnotes["5.430A"]) == "WRC-15"
    assert wrc_tag(footnotes["5.429"]) == "WRC-23"
    assert wrc_tag(footnotes["5.433"]) is None
    assert wrc_tag("... in accordance with Resolution 223 (Rev.WRC-23). (WRC-2000)") == "WRC-2000"


def test_footnote_order() -> None:
    ids = ["5.430A", "5.149", "5.429", "5.435B", "5.282", "5.429A", "5.430"]
    assert sorted(ids, key=footnote_sort_key) == ["5.149", "5.282", "5.429", "5.429A", "5.430", "5.430A", "5.435B"]


# ---- countries -------------------------------------------------------------------------


@pytest.mark.parametrize(("footnote_id", "count"), [("5.429", 43), ("5.433A", 15), ("5.435B", 15), ("5.429B", 49)])
def test_country_counts_match_the_hand_count(footnotes: dict[str, str], footnote_id: str, count: int) -> None:
    assert len(extract_countries(footnotes[footnote_id])) == count


def test_country_names_as_printed(footnotes: dict[str, str]) -> None:
    assert extract_countries(footnotes["5.432"]) == [
        "Korea (Rep. of)", "Japan", "Pakistan", "Dem. People\u2019s Rep. of Korea",
    ]  # fmt: skip
    first_list = extract_countries(footnotes["5.429"])
    assert first_list[:3] == ["Saudi Arabia", "Bahrain", "Bangladesh"]  # treaty order, not English alphabetical
    assert {"Kenya", "Palestine", "United Arab Emirates", "Syrian Arab Republic", "Yemen"} <= set(first_list)
    assert "New Zealand" in first_list and first_list.count("Mongolia") == 1  # the second sentence is not a list


def test_names_containing_and_are_not_split(footnotes: dict[str, str]) -> None:
    americas = extract_countries(footnotes["5.435B"])
    assert "Trinidad and Tobago" in americas
    assert "French overseas departments and communities in Region 2" in americas
    assert "overseas countries and territories within the Kingdom of the Netherlands in Region 2" in americas
    assert "Sao Tome and Principe" in extract_countries(footnotes["5.429B"])


def test_lead_in_forms(footnotes: dict[str, str]) -> None:
    assert extract_countries(footnotes["5.429F"]) == [
        "Cambodia", "India", "Indonesia", "Lao P.D.R.", "Pakistan", "Philippines", "Singapore", "Viet Nam",
    ]  # fmt: skip
    assert extract_countries(footnotes["5.435A"]) == ["Angola", "Botswana", "Guinea", "Lesotho", "Malawi", "South Sudan"]
    assert extract_countries(footnotes["5.435"]) == ["Japan"]


@pytest.mark.parametrize("footnote_id", ["5.282", "5.430A", "5.433"])
def test_footnotes_without_a_country_list(footnotes: dict[str, str], footnote_id: str) -> None:
    assert extract_countries(footnotes[footnote_id]) == []


# ---- cross-references ------------------------------------------------------------------


def test_cross_refs_of_5_430a(footnotes: dict[str, str]) -> None:
    refs = extract_cross_refs(footnotes["5.430A"])
    assert refs["provisions"] == ["9.21", "9.17", "9.18"]
    assert refs["tables"] == ["21-4"]
    assert refs["footnotes"] == [] and refs["resolutions"] == []  # "(WRC-15)" and "(Edition of 2004)" are not references


def test_footnote_references_are_separated_from_other_provisions(footnotes: dict[str, str]) -> None:
    assert extract_cross_refs(footnotes["5.434B"])["footnotes"] == ["5.434A"]
    assert extract_cross_refs(footnotes["5.432"]) == {
        "provisions": ["5.33"],
        "footnotes": [],
        "articles": [],
        "resolutions": [],
        "tables": [],
        "appendices": [],
        "recommendations": [],
    }
    assert is_table_footnote("5.53") and is_table_footnote("5.228AA")
    assert not is_table_footnote("5.43A") and not is_table_footnote("9.21")


def test_resolution_forms(footnotes: dict[str, str]) -> None:
    assert extract_cross_refs(footnotes["5.429B"])["resolutions"] == ["223 (Rev.WRC-23)"]
    plural = "see Resolutions 224 (Rev.WRC-23) and 749 (Rev.WRC-23). (WRC-23)"
    assert extract_cross_refs(plural)["resolutions"] == ["224 (Rev.WRC-23)", "749 (Rev.WRC-23)"]
    note = "Pursuant to Resolution 99 (Rev. Dubai, 2018) of the Plenipotentiary Conference"
    assert extract_cross_refs(note)["resolutions"] == ["99 (Rev. Dubai, 2018)"]
    assert extract_cross_refs("Resolution 416 (WRC-07) applies.")["resolutions"] == ["416 (WRC-07)"]


def test_lists_ranges_articles_appendices_and_recommendations() -> None:
    text = (
        "subject to Nos. 5.16 to 5.20, 5.21 and 23.3 to 23.10, and to No. 9.21 or No. 5.43A; "
        "conditions are prescribed in Articles 31 and 52 and in Article 29 (see Appendices 15 and 17 "
        "and Appendix 30B); the most recent version of Recommendation ITU-R M.2010 should be applied."
    )
    refs = extract_cross_refs(text)
    assert refs["provisions"] == ["5.16", "5.20", "5.21", "23.3", "23.10", "9.21", "5.43A"]
    assert refs["articles"] == ["31", "52", "29"]
    assert refs["appendices"] == ["15", "17", "30B"]
    assert refs["recommendations"] == ["ITU-R M.2010"]


def test_singular_article_does_not_swallow_a_following_number() -> None:
    assert extract_cross_refs("in accordance with Article 21 and 4 kHz bandwidth")["articles"] == ["21"]
