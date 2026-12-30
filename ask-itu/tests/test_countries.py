"""Country resolver tests (REQ-SC-002: every country identifier leaves the gateway as ISO 3166-1 alpha-3)."""

from __future__ import annotations

import re

import pytest

from one_itu_common.countries import (
    Country,
    CountryLookupError,
    all_countries,
    country_by_iso3,
    normalize_name,
    resolve_country,
)

# Spellings a user, ITU publications or UN lists use. The REQ-SC-002 target is 100 % of this list.
SPELLINGS = [
    ("Kenya", "KEN"), ("kenya", "KEN"), ("KENYA", "KEN"), ("  Kenya  ", "KEN"), ("KE", "KEN"), ("ke", "KEN"),
    ("KEN", "KEN"), ("ken", "KEN"),
    ("Morocco", "MAR"), ("MA", "MAR"), ("MAR", "MAR"),
    ("United States", "USA"), ("United States of America", "USA"), ("USA", "USA"), ("US", "USA"),
    ("U.S.A.", "USA"), ("the United States", "USA"),
    ("United Kingdom", "GBR"), ("UK", "GBR"), ("Great Britain", "GBR"), ("Britain", "GBR"),
    ("United Kingdom of Great Britain and Northern Ireland", "GBR"),
    ("South Korea", "KOR"), ("Korea (Rep. of)", "KOR"), ("Republic of Korea", "KOR"), ("Korea, Republic of", "KOR"),
    ("KR", "KOR"), ("North Korea", "PRK"), ("Dem. People's Rep. of Korea", "PRK"), ("DPRK", "PRK"),
    ("Russia", "RUS"), ("Russian Federation", "RUS"),
    ("Iran", "IRN"), ("Iran (Islamic Republic of)", "IRN"), ("Islamic Republic of Iran", "IRN"),
    ("Côte d'Ivoire", "CIV"), ("Cote d'Ivoire", "CIV"), ("Cote d Ivoire", "CIV"), ("COTE D'IVOIRE", "CIV"),
    ("Ivory Coast", "CIV"),
    ("Türkiye", "TUR"), ("Turkiye", "TUR"), ("Turkey", "TUR"),
    ("Viet Nam", "VNM"), ("Vietnam", "VNM"),
    ("Tanzania", "TZA"), ("United Republic of Tanzania", "TZA"),
    ("DR Congo", "COD"), ("Democratic Republic of the Congo", "COD"), ("Congo (Dem. Rep.)", "COD"),
    ("Congo", "COG"), ("Congo-Brazzaville", "COG"),
    ("Bolivia", "BOL"), ("Bolivia (Plurinational State of)", "BOL"),
    ("Venezuela", "VEN"), ("Syria", "SYR"), ("Laos", "LAO"), ("Lao P.D.R.", "LAO"),
    ("Czech Republic", "CZE"), ("Czechia", "CZE"),
    ("Cape Verde", "CPV"), ("Cabo Verde", "CPV"),
    ("Eswatini", "SWZ"), ("Swaziland", "SWZ"),
    ("Myanmar", "MMR"), ("Burma", "MMR"),
    ("St. Lucia", "LCA"), ("Saint Lucia", "LCA"),
    ("Trinidad & Tobago", "TTO"), ("Trinidad and Tobago", "TTO"),
    ("Hong Kong, China", "HKG"), ("Hong Kong", "HKG"),
    ("The Gambia", "GMB"), ("Gambia", "GMB"),
    ("Netherlands", "NLD"), ("the Netherlands", "NLD"),
    ("Moldova", "MDA"), ("Micronesia", "FSM"), ("Palestine", "PSE"), ("Brunei", "BRN"),
    ("São Tomé and Príncipe", "STP"), ("Sao Tome and Principe", "STP"),
    ("Curaçao", "CUW"), ("Réunion", "REU"), ("Åland Islands", "ALA"),
    ("Guinea-Bissau", "GNB"), ("Guinea Bissau", "GNB"), ("Timor-Leste", "TLS"), ("East Timor", "TLS"),
]


@pytest.mark.parametrize(("spelling", "iso3"), SPELLINGS)
def test_spelling_resolves_to_alpha3(spelling: str, iso3: str):
    assert resolve_country(spelling).iso3 == iso3


def test_table_holds_the_249_iso_3166_1_entries_with_unique_codes():
    countries = all_countries()
    assert len(countries) == 249
    assert len({c.iso3 for c in countries}) == 249
    assert len({c.iso2 for c in countries}) == 249
    assert all(re.fullmatch(r"[A-Z]{3}", c.iso3) and re.fullmatch(r"[A-Z]{2}", c.iso2) for c in countries)


@pytest.mark.parametrize("country", all_countries(), ids=lambda c: c.iso3)
def test_every_entry_round_trips_by_alpha3_alpha2_and_name(country: Country):
    assert resolve_country(country.iso3) == country
    assert resolve_country(country.iso2.lower()) == country
    assert resolve_country(country.name) == country
    assert resolve_country(country.name.upper()) == country
    assert country_by_iso3(country.iso3.lower()) == country


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Korea", {"KOR", "PRK"}), ("korea", {"KOR", "PRK"}), ("Virgin Islands", {"VGB", "VIR"})],
)
def test_ambiguous_name_is_refused_and_lists_the_candidates(text: str, expected: set[str]):
    with pytest.raises(CountryLookupError) as caught:
        resolve_country(text)
    assert caught.value.ambiguous
    assert {s[-4:-1] for s in caught.value.suggestions} == expected


@pytest.mark.parametrize(
    ("text", "suggested"),
    [("Kenia", "Kenya (KEN)"), ("Frnace", "France (FRA)"), ("Nigerai", "Nigeria (NGA)"), ("Morroco", "Morocco (MAR)")],
)
def test_misspelling_is_never_guessed_but_close_matches_are_offered(text: str, suggested: str):
    with pytest.raises(CountryLookupError) as caught:
        resolve_country(text)
    assert not caught.value.ambiguous
    assert suggested in caught.value.suggestions


@pytest.mark.parametrize("text", ["", "   ", "Atlantis", "ZZ", "ZZZ", "12", "Europe", "'; DROP TABLE countries; --"])
def test_unknown_text_raises(text: str):
    with pytest.raises(CountryLookupError):
        resolve_country(text)


def test_unknown_code_is_none():
    assert country_by_iso3("ZZZ") is None


def test_normalization_ignores_case_accents_and_punctuation():
    assert normalize_name("  CÔTE-d’Ivoire ") == normalize_name("cote d'ivoire")
    assert normalize_name("St. Kitts & Nevis") == normalize_name("Saint Kitts and Nevis")
    assert normalize_name("The Bahamas") == normalize_name("bahamas")
