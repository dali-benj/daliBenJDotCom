"""Full-text query builder and country matching of Suite B (REQ-FN-203, REQ-QA-006).

The first part needs no database. The second part runs generated hostile input straight against
the FTS5 table of the real corpus: no input may raise, whatever characters it contains.
"""

from __future__ import annotations

import itertools
import sqlite3
import string
from collections.abc import Iterator
from pathlib import Path

import pytest

from mcp_server.suites.rr_search import CountryFilter, build_match, corpus_country_names, search, search_terms
from one_itu_common.countries import CountryLookupError, resolve_country
from one_itu_common.db import open_corpus


@pytest.fixture(scope="module")
def conn(corpus_db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_corpus(corpus_db_path)
    yield connection
    connection.close()


@pytest.mark.parametrize(
    ("query", "terms"),
    [
        ("Kenya", ["Kenya"]),
        ("  IMT   Kenya ", ["IMT", "Kenya"]),
        ("fixed-satellite", ["fixed-satellite"]),
        ('"power flux-density" Kenya', ["power flux-density", "Kenya"]),
        ('IMT "fixed satellite" "space-to-Earth"', ["IMT", "fixed satellite", "space-to-Earth"]),
        ("5.430A", ["5.430A"]),
        ("No. 9.21", ["No", "9.21"]),
        ("3 400-3 600 MHz", ["3", "400-3", "600", "MHz"]),
        ("Côte d’Ivoire", ["Côte", "d’Ivoire"]),
        ("kenya KENYA Kenya", ["kenya"]),
        ("footnote_id:5.430A", ["footnote", "id", "5.430A"]),
        ("(kenya OR imt) AND NOT near", ["kenya", "OR", "imt", "AND", "NOT", "near"]),
        ("imt* ^kenya -radar", ["imt", "kenya", "radar"]),
        ('"unbalanced phrase', ["unbalanced", "phrase"]),
        ('"" "(" ")"', []),
        ("--- ... ''' ***", []),
        ("", []),
    ],
)
def test_query_is_split_into_words_and_quoted_phrases(query, terms):
    assert search_terms(query) == terms


def test_every_term_is_a_quoted_fts5_string():
    assert (
        build_match(["IMT", "power flux-density", "5.430A"], "AND")
        == '"IMT" AND "power flux-density" AND "5.430A"'
    )
    assert build_match(["kenya", "OR", "imt"], "OR") == '"kenya" OR "OR" OR "imt"'


@pytest.mark.parametrize("query", ['say "hi"', 'a"b"c', '"""', 'x " y " z "', '"\'"', '\\"kenya\\"'])
def test_a_term_never_contains_a_double_quote(query):
    assert all('"' not in term for term in search_terms(query))


def test_operators_typed_by_the_user_do_not_change_the_result(conn):
    plain = {hit.footnote_id for hit in search(conn, search_terms("kenya"), "AND")}
    assert plain == {"5.429", "5.429B", "5.434B"}
    # In real FTS5 syntax this would mean "kenya, minus footnotes that mention radiolocation".
    negated = {hit.footnote_id for hit in search(conn, search_terms("kenya NOT radiolocation"), "AND")}
    assert negated == {"5.429", "5.429B"}  # the three words are all required: 5.434B has no "radiolocation"
    # In real FTS5 syntax this would restrict the match to one column.
    column = search(conn, search_terms("verbatim_text: kenya"), "AND")
    assert column == []  # "verbatim" and "text" are searched as words, and no footnote contains them


def test_generated_hostile_input_never_raises(conn):
    words = ["kenya", "AND", "OR", "NOT", "NEAR", "footnote_id", "x"]
    marks = [c for c in string.punctuation] + ["\x00", "\n", "«", "»", "…", "\u202e", "%", "\\\\"]
    queries = [mark for mark in marks]
    queries += [f"{a}{b}" for a, b in itertools.product(marks, repeat=2)]
    queries += [f"{word}{mark}" for word, mark in itertools.product(words, marks)]
    queries += [f"{mark}{word}{mark} {word}" for word, mark in itertools.product(words, marks)]
    queries += [f"{a} {mark} {b}" for a, b, mark in itertools.product(words[:5], words[:5], marks[:12])]
    assert len(queries) > 2000
    for query in queries:
        terms = search_terms(query)
        for operator in ("AND", "OR"):
            hits = search(conn, terms, operator) if terms else []
            assert all(hit.footnote_id.startswith("5.") for hit in hits), query
    assert conn.execute("SELECT count(*) FROM rr_clauses_fts").fetchone()[0] == 27


def test_search_ranks_best_first_and_marks_the_match(conn):
    hits = search(conn, ["radionavigation"], "AND")
    assert [hit.footnote_id for hit in hits] == ["5.430"]
    assert "«radionavigation»" in hits[0].snippet and hits[0].countries == ("Kyrgyzstan", "Turkmenistan")
    assert (hits[0].wrc_tag, hits[0].source_page, hits[0].lead_in) == (
        "WRC-19",
        "RR5-93",
        "Additional allocation",
    )
    many = search(conn, ["IMT"], "AND")
    assert [hit.score for hit in many] == sorted((hit.score for hit in many), reverse=True)


def test_search_matches_accented_text_without_accents(conn):
    assert {hit.footnote_id for hit in search(conn, search_terms("cote d'ivoire"), "AND")} == {
        "5.429",
        "5.429B",
        "5.434B",
    }
    assert {hit.footnote_id for hit in search(conn, search_terms('"sao tome"'), "AND")} == {
        "5.429A",
        "5.429B",
        "5.434B",
    }


@pytest.mark.parametrize(
    ("query", "names", "partial"),
    [
        ("Kenya", {"Kenya"}, False),
        ("kenya", {"Kenya"}, False),
        ("KEN", {"Kenya"}, False),
        ("Cote d'Ivoire", {"Côte d'Ivoire", "Côte d’Ivoire"}, False),
        ("Ivory Coast", {"Côte d'Ivoire", "Côte d’Ivoire"}, False),
        ("sao tome and principe", {"Sao Tome and Principe", "Sao Tomé and Principe"}, False),
        ("South Korea", {"Korea (Rep. of)"}, False),
        ("North Korea", {"Dem. People’s Rep. of Korea"}, False),
        ("Korea", {"Korea (Rep. of)", "Dem. People’s Rep. of Korea"}, True),
        ("Guinea", {"Guinea"}, False),
        ("Congo", {"Congo (Rep. of the)"}, False),
        ("DRC", {"Dem. Rep. of the Congo"}, False),
        ("Central African Republic", {"Central African Republic", "Central African Rep."}, False),
        ("the United Arab Emirates", {"United Arab Emirates"}, False),
        (
            "Netherlands",
            {"overseas countries and territories within the Kingdom of the Netherlands in Region 2"},
            True,
        ),
        ("Atlantis", set(), False),
        ("France", set(), False),
    ],
)
def test_country_filter_matches_names_in_the_footnote_lists(conn, query, names, partial):
    country_filter = CountryFilter(query, corpus_country_names(conn))
    assert country_filter.names == names
    assert country_filter.partial is partial and country_filter.searchable is True


def test_country_filter_without_letters_is_not_searchable(conn):
    country_filter = CountryFilter("(*)", corpus_country_names(conn))
    assert country_filter.searchable is False and country_filter.names == set()


def test_country_filter_keeps_the_order_of_the_footnote_list(conn):
    country_filter = CountryFilter("Korea", corpus_country_names(conn))
    listed = ["Korea (Rep. of)", "Japan", "Pakistan", "Dem. People’s Rep. of Korea"]
    assert country_filter.matched(listed) == ["Korea (Rep. of)", "Dem. People’s Rep. of Korea"]


def test_every_state_named_in_a_footnote_resolves_in_the_shared_country_table(conn):
    """A name copied from a footnote's country list must also work as a `country` argument of Suite A."""
    unresolved = []
    for name in sorted(corpus_country_names(conn)):
        if "overseas" in name:  # groups of territories, not one ISO 3166-1 entry
            continue
        try:
            resolve_country(name)
        except CountryLookupError:
            unresolved.append(name)
    assert unresolved == []
    assert resolve_country("Central African Rep.").iso3 == "CAF"
