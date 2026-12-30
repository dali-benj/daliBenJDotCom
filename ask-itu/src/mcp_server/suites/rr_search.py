"""Full-text search over the ingested Radio Regulations footnotes (REQ-FN-203, REQ-QA-006).

Two parts:

* `build_match` turns free user text into an FTS5 MATCH expression. User text never reaches FTS5
  as syntax: the input is tokenized here, every token is wrapped in double quotes (an FTS5 string),
  and a token cannot contain a double quote. Operators, column filters, parentheses and prefix
  stars typed by the user are therefore searched as plain words or dropped.
* `CountryFilter` matches a country name against the country lists of the footnotes, ignoring
  case, accents and apostrophes.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from one_itu_common.countries import CountryLookupError, normalize_name, resolve_country

SNIPPET_OPEN, SNIPPET_CLOSE = "«", "»"

_PHRASE_OR_CHUNK = re.compile(r'"([^"]*)"|([^\s"]+)')
# Letters and digits, with dots, hyphens and apostrophes allowed inside: "5.430A", "fixed-satellite", "d'Ivoire".
_WORD = re.compile(r"[^\W_]+(?:[.\-'’][^\W_]+)*")

Operator = Literal["AND", "OR"]


def search_terms(query: str) -> list[str]:
    """Words and quoted phrases of the query, in order, without duplicates.

    `"power flux-density" Kenya` gives ["power flux-density", "Kenya"]: the quoted part stays one
    phrase, everything else is one term per word.
    """
    terms: dict[str, str] = {}
    for phrase, chunk in _PHRASE_OR_CHUNK.findall(query):
        words = _WORD.findall(phrase or chunk)
        for term in [" ".join(words)] if phrase and words else words:
            terms.setdefault(term.casefold(), term)
    return list(terms.values())


def build_match(terms: Sequence[str], operator: Operator) -> str:
    """FTS5 MATCH expression in which every term is a quoted string."""
    return f" {operator} ".join(f'"{term}"' for term in terms)


@dataclass(frozen=True)
class Hit:
    footnote_id: str
    snippet: str
    score: float  # higher is better
    countries: tuple[str, ...]
    wrc_tag: str | None
    lead_in: str | None
    source_page: str
    pdf_page: int | None


# bm25() returns lower-is-better values. A match on the footnote number outweighs a match in the text,
# so that searching "5.430A" lists that footnote before the footnotes that refer to it.
_SEARCH = """
SELECT rr_clauses_fts.footnote_id AS footnote_id,
       snippet(rr_clauses_fts, 1, :open, :close, ' … ', 32) AS snippet,
       bm25(rr_clauses_fts, 8.0, 1.0, 1.0) AS rank,
       n.countries_json, n.wrc_tag, n.lead_in, n.source_page, n.pdf_page
FROM rr_clauses_fts
JOIN rr_footnotes AS n ON n.footnote_id = rr_clauses_fts.footnote_id
WHERE rr_clauses_fts MATCH :match
ORDER BY rank, rr_clauses_fts.footnote_id
"""


def search(conn: sqlite3.Connection, terms: Sequence[str], operator: Operator) -> list[Hit]:
    """All footnotes matching the terms, best first."""
    params = {"match": build_match(terms, operator), "open": SNIPPET_OPEN, "close": SNIPPET_CLOSE}
    return [
        Hit(
            footnote_id=row["footnote_id"],
            snippet=row["snippet"],
            score=round(-row["rank"], 4),
            countries=tuple(json.loads(row["countries_json"])),
            wrc_tag=row["wrc_tag"],
            lead_in=row["lead_in"],
            source_page=row["source_page"],
            pdf_page=row["pdf_page"],
        )
        for row in conn.execute(_SEARCH, params)
    ]


def corpus_country_names(conn: sqlite3.Connection) -> set[str]:
    """Every country or territory name that appears in a footnote's country list."""
    rows = conn.execute("SELECT countries_json FROM rr_footnotes WHERE countries_json != '[]'")
    return {name for row in rows for name in json.loads(row["countries_json"])}


@lru_cache(maxsize=1024)
def _iso3(name: str) -> str | None:
    """ISO 3166-1 alpha-3 code of a name, also trying it with the treaty's abbreviations written out."""
    expanded = name.replace("Rep.", "Republic").replace("Dem.", "Democratic")
    for spelling in dict.fromkeys((name, expanded)):
        try:
            return resolve_country(spelling).iso3
        except CountryLookupError:
            continue
    return None


class CountryFilter:
    """Which names in the footnote country lists a user-supplied country refers to.

    Exact tier: the same name after folding case, accents and punctuation, or the same ISO 3166-1
    country ("South Korea" finds "Korea (Rep. of)"). Partial tier, used only when the corpus has
    no exact match: every word of the query is a word of the name ("Netherlands" finds "overseas
    countries and territories within the Kingdom of the Netherlands in Region 2").
    """

    def __init__(self, query: str, corpus_names: Iterable[str]) -> None:
        key = normalize_name(query)
        iso3 = _iso3(query)
        words = set(key.split())
        names = list(corpus_names)
        exact = {n for n in names if normalize_name(n) == key or (iso3 is not None and _iso3(n) == iso3)}
        partial = {n for n in names if words and words <= set(normalize_name(n).split())}
        self.searchable = bool(words)
        self.names = exact or partial
        self.partial = not exact and bool(partial)

    def matched(self, countries: Iterable[str]) -> list[str]:
        return [name for name in countries if name in self.names]
