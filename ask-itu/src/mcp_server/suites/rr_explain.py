"""Rule-based decomposition of one Article 5 footnote into typed facts (REQ-FN-204, LIM-05).

No language model runs here and nothing is paraphrased freely. The method:

1. The footnote body is split into sentences.
2. Every rule of `rr_rules` is tried on every sentence. A match is a `Fact`: typed fields, the
   verbatim excerpt it came from, and one plain-language sentence built from a fixed template.
3. Countries, Regions, frequency bands, services and cited provisions are located the same way.
4. Every word of the footnote must end up inside an excerpt. Words that no rule accounted for
   are returned under `unparsed_text` and are never guessed at.

The result fields are the ones REQ-FN-204 names: binding_scope, affected_services,
geographic_applicability, technical_conditions, cited_anchors.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from .rr_corpus import NOT_IN_CORPUS, Attachment, Boundary, Footnote, footnote_anchor
from .rr_rules import (
    ALLOCATION_STATEMENT,
    CITATIONS,
    CLAUSE_TYPE_BY_KIND,
    CLAUSE_TYPES,
    RANGE_MENTION,
    REGIONS,
    RULES,
    SCOPE_KINDS,
    SERVICE_MENTION,
    Fact,
    Role,
    provision_numbers,
    service_names,
)

NOT_LEGAL_ADVICE = (
    "Assistive, rule-based reading of the footnote, produced without a language model. It is not legal or"
    " regulatory advice. Only the verbatim text of the Radio Regulations published by the ITU is authoritative."
)

_REGION_MENTION = re.compile(rf"(?:[Ii]n the following countries (?:of|in) |[Ii]n |of )?{REGIONS}")
_COUNTRY_LEAD = re.compile(r"(?:[Ii]n the following countries (?:of|in) Region [123]: |[Ii]n )(?:the )?$")
_SENTENCE_BREAK = re.compile(r"(?<=\.)\s+(?=[A-Z])")
_ABBREVIATION = re.compile(r"\b(?:Nos?|Rep|Dem|Rev)\.$")
_PUNCTUATION = " .,;:()"
_MHZ_PER_UNIT = {"kHz": 0.001, "MHz": 1.0, "GHz": 1000.0}
_BINDING_TERMS = ("shall not", "shall", "may", "are urged to", "subject to")

# Words that carry no obligation on their own. A leftover made only of these is not reported as unparsed.
_CONNECTIVES = frozenset(
    {"", *"and or the it however thereafter also in of to that such this see frequency band bands".split()}
)
_CITED_ANCHOR = {
    "provision": "RR {}",
    "article": "RR Article {}",
    "table": "RR Table {}",
    "resolution": "Resolution {}",
}


# --------------------------------------------------------------------------------------
# Text structure: body, sentences, coverage
# --------------------------------------------------------------------------------------

Span = tuple[int, int]


def _body(footnote: Footnote) -> str:
    """The footnote without the trailing conference tag, which is metadata and not part of the rule."""
    tag = f" ({footnote.wrc_tag})"
    text = footnote.verbatim_text
    return text[: -len(tag)] if footnote.wrc_tag and text.endswith(tag) else text


def _sentences(body: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for found in _SENTENCE_BREAK.finditer(body):
        if not _ABBREVIATION.search(body, start, found.start()):
            spans.append((start, found.start()))
            start = found.end()
    spans.append((start, len(body)))
    return spans


def _facts(body: str, sentences: Sequence[Span]) -> list[Fact]:
    found = [
        builder(match)
        for start, end in sentences
        for pattern, builder in RULES
        for match in pattern.finditer(body, start, end)
    ]
    return sorted(found, key=lambda fact: (fact.start, fact.end))


def _unparsed(body: str, sentences: Sequence[Span], covered: Sequence[Span]) -> list[dict[str, Any]]:
    """Sentences that contain words no rule accounted for, with those words."""
    is_covered = bytearray(len(body))
    for start, end in covered:
        is_covered[start:end] = b"\x01" * (end - start)
    report: list[dict[str, Any]] = []
    for start, end in sentences:
        leftovers = [
            fragment for a, b in _gaps(is_covered, start, end) if (fragment := _meaningful(body[a:b]))
        ]
        if leftovers:
            report.append({"sentence": body[start:end], "unrecognised": leftovers})
    return report


def _meaningful(fragment: str) -> str:
    """The fragment without the connectives and punctuation at its two ends; empty when nothing else is left."""
    words = fragment.split()
    while words and words[0].strip(_PUNCTUATION).casefold() in _CONNECTIVES:
        words.pop(0)
    while words and words[-1].strip(_PUNCTUATION).casefold() in _CONNECTIVES:
        words.pop()
    return " ".join(words).strip(_PUNCTUATION)


def _gaps(is_covered: bytearray, start: int, end: int) -> Iterator[Span]:
    gap_start: int | None = None
    for index in range(start, end):
        if not is_covered[index] and gap_start is None:
            gap_start = index
        elif is_covered[index] and gap_start is not None:
            yield gap_start, index
            gap_start = None
    if gap_start is not None:
        yield gap_start, end


# --------------------------------------------------------------------------------------
# Entities: countries, Regions, bands, services, citations
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CountryList:
    """Where the country list is printed: `start` includes the words that introduce it."""

    start: int
    names_start: int
    end: int


def _country_list(body: str, countries: Sequence[str]) -> CountryList | None:
    """Locate the country list as printed by finding each stored name in order."""
    cursor, first = 0, -1
    for name in countries:
        position = body.find(name, cursor)
        if position < 0:
            return None
        first = position if first < 0 else first
        cursor = position + len(name)
    if first < 0:
        return None
    lead = _COUNTRY_LEAD.search(body, 0, first)
    end = cursor + 1 if body[cursor : cursor + 1] == "*" else cursor
    return CountryList(lead.start() if lead else first, first, end)


def _within(span: Span, outer: Span) -> bool:
    return outer[0] <= span[0] and span[1] <= outer[1]


def _region_numbers(text: str) -> list[str]:
    return re.findall(r"[123]", text.partition("Region")[2])


def _regions(
    body: str, countries: CountryList | None, bands: Sequence[re.Match[str]]
) -> list[dict[str, Any]]:
    """Region mentions with what they qualify: the whole clause, or one band of a list.

    A Region inside a country name ("French overseas communities of Region 3") is neither.
    """
    in_names = (countries.names_start, countries.end) if countries else None
    found = [
        (m.start(), {"regions": _region_numbers(m.group()), "scope": "clause", "excerpt": m.group()})
        for m in _REGION_MENTION.finditer(body)
        if not (in_names and _within(m.span(), in_names))
        and not any(_within(m.span(), b.span()) for b in bands)
    ]
    found += [
        (b.start(), {"regions": _region_numbers(b["regions"]), "scope": "band", "excerpt": b.group()})
        for b in bands
        if b["regions"]
    ]
    unique: dict[str, dict[str, Any]] = {}
    for _, record in sorted(found, key=lambda item: item[0]):
        unique.setdefault(record["excerpt"], record)
    return list(unique.values())


def _band_record(m: re.Match[str], boundary: Boundary) -> dict[str, Any]:
    factor = _MHZ_PER_UNIT[m["unit"]]
    low, high = (round(float(m[edge].replace(" ", "")) * factor, 6) for edge in ("low", "high"))
    record: dict[str, Any] = {
        "excerpt": m.group(),
        "start_mhz": low,
        "end_mhz": high,
        "in_corpus_slice": boundary.overlaps(low, high),
    }
    if m["regions"]:
        record["regions"] = _region_numbers(m["regions"])
    return record


def _affected_services(body: str, facts: Sequence[Fact]) -> list[dict[str, Any]]:
    """Every service the text names, with the role the surrounding rule gives it.

    A service that no rule gave a role is listed once as "mentioned".
    """
    roles = [role for fact in facts for role in fact.roles]
    records: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    for mention in SERVICE_MENTION.finditer(body):
        holders = [role for role in roles if _within(mention.span(), (role.start, role.end))]
        for role in holders or [Role(mention.start(), mention.end(), "mentioned")]:
            for name in service_names(mention["names"]):
                record: dict[str, Any] = {"service": name, "role": role.role, "category": role.category}
                if mention["direction"]:
                    record["direction"] = mention["direction"]
                records.setdefault(
                    (name, role.role, role.category), {**record, "excerpt": body[role.start : role.end]}
                )
    with_role = {name for name, role, _ in records if role != "mentioned"}
    return [r for r in records.values() if r["role"] != "mentioned" or r["service"] not in with_role]


def _citations(body: str, corpus_ids: Collection[str]) -> list[tuple[Span, dict[str, Any]]]:
    """Provisions, Articles, Tables and Resolutions the text refers to, with whether their text is in the corpus."""
    found: list[tuple[Span, dict[str, Any]]] = []
    for kind, pattern in CITATIONS:
        for m in pattern.finditer(body):
            ids = provision_numbers(m["ids"]) if kind == "provision" else [m["ids"]]
            found.extend((m.span(), _citation(kind, cited, m, corpus_ids)) for cited in ids)
    return sorted(found, key=lambda item: item[0])


def _citation(kind: str, cited: str, m: re.Match[str], corpus_ids: Collection[str]) -> dict[str, Any]:
    if kind == "provision" and cited in corpus_ids:
        return {"anchor": footnote_anchor(cited), "kind": "footnote", "in_corpus": True, "excerpt": m.group()}
    anchor = _CITED_ANCHOR[kind].format(cited)
    record: dict[str, Any] = {"anchor": anchor, "kind": kind, "in_corpus": False, "note": NOT_IN_CORPUS}
    if kind == "table" and m["edition"]:
        record["edition_cited"] = m["edition"]
    return {**record, "excerpt": m.group()}


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------


def _clause_types(footnote: Footnote, body: str, facts: Sequence[Fact]) -> list[dict[str, str]]:
    """The printed lead-in first, then the types the recognised facts imply. Never empty."""
    types: list[dict[str, str]] = []
    if footnote.lead_in and body.startswith(f"{footnote.lead_in}:"):
        types.append({"value": footnote.lead_in, "excerpt": f"{footnote.lead_in}:"})
    for value in CLAUSE_TYPES:
        if value == ALLOCATION_STATEMENT and types:
            continue  # the printed lead-in already says what kind of allocation it is
        source = next((fact for fact in facts if CLAUSE_TYPE_BY_KIND.get(fact.kind) == value), None)
        if source is not None:
            types.append({"value": value, "excerpt": body[source.start : source.end]})
    return types or [{"value": "Other", "excerpt": body}]


def _binding_terms(body: str) -> list[dict[str, Any]]:
    counts = {term: len(re.findall(rf"\b{term}\b", body)) for term in _BINDING_TERMS}
    counts["shall"] -= counts["shall not"]
    return [{"term": term, "occurrences": count} for term, count in counts.items() if count]


def _serialize(body: str, fact: Fact) -> dict[str, Any]:
    return {"type": fact.kind, **fact.fields, "excerpt": body[fact.start : fact.end]}


def _join(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _geography(
    footnote: Footnote,
    body: str,
    countries: CountryList | None,
    bands: Sequence[re.Match[str]],
    rows: Sequence[Attachment],
) -> dict[str, Any]:
    regions = _regions(body, countries, bands)
    geography: dict[str, Any] = {
        "regions": regions,
        "countries": list(footnote.countries),
        "countries_excerpt": body[countries.start : countries.end] if countries else None,
        "page_note": footnote.page_note,
        "table_rows": [row.as_dict() for row in rows],
    }
    if not regions and not footnote.countries:
        geography["note"] = (
            "The footnote text names no country and no Region. Its geographic reach follows from the Table rows"
            " it is attached to (`table_rows`), which come from the Table of Frequency Allocations, not from this text."
        )
    return geography


def _line(text: str, sources: Sequence[str]) -> dict[str, Any]:
    return {"text": text, "derived_from": list(sources)}


def _scope_lines(geography: dict[str, Any], bands: Sequence[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Template sentences for the countries, Regions and bands the text names."""
    countries = geography["countries"]
    if geography["countries_excerpt"]:
        named = _join(countries) if len(countries) <= 6 else f"{len(countries)} countries or territories"
        yield _line(f"Named in the text: {named}.", [geography["countries_excerpt"]])
    for region in (r for r in geography["regions"] if r["scope"] == "clause"):
        label = "Regions" if len(region["regions"]) > 1 else "Region"
        yield _line(f"Names {label} {_join(region['regions'])}.", [region["excerpt"]])
    excerpts = [band["excerpt"] for band in bands]
    in_slice = [band["excerpt"] for band in bands if band["in_corpus_slice"]]
    if 0 < len(bands) <= 3:
        yield _line(f"Frequency bands named: {_join(excerpts)}.", excerpts)
    elif bands:
        overlap = f"; within the v1 corpus slice: {_join(in_slice)}" if in_slice else ""
        yield _line(f"Names {len(bands)} frequency bands{overlap}.", in_slice or excerpts)


def explain(
    footnote: Footnote, rows: Sequence[Attachment], corpus_ids: Collection[str], boundary: Boundary
) -> dict[str, Any]:
    """Decompose one footnote. Every value is a verbatim excerpt or a typed fact that carries its excerpt."""
    body = _body(footnote)
    sentences = _sentences(body)
    facts = _facts(body, sentences)
    types = _clause_types(footnote, body, facts)
    countries = _country_list(body, footnote.countries)
    band_matches = list(RANGE_MENTION.finditer(body))
    bands = [_band_record(m, boundary) for m in _unique(band_matches)]
    geography = _geography(footnote, body, countries, band_matches, rows)
    citations = _citations(body, corpus_ids)

    covered: list[Span] = [(fact.start, fact.end) for fact in facts]
    covered += [(0, len(types[0]["excerpt"]))] if types[0]["value"] == footnote.lead_in else []
    covered += [(countries.start, countries.end)] if countries else []
    covered += [m.span() for m in (*band_matches, *_REGION_MENTION.finditer(body))]
    covered += [span for span, _ in citations]

    return {
        "anchor": footnote.anchor,
        "footnote_id": footnote.footnote_id,
        "verbatim_text": footnote.verbatim_text,
        "wrc_tag": footnote.wrc_tag,
        "source_page": footnote.source_page,
        "pdf_page": footnote.pdf_page,
        "edition": footnote.edition,
        "binding_scope": {
            "clause_type": types[0]["value"],
            "clause_types": types,
            "frequency_bands": bands,
            "statements": [_serialize(body, fact) for fact in facts if fact.kind in SCOPE_KINDS],
            "binding_terms": _binding_terms(body),
        },
        "affected_services": _affected_services(body, facts),
        "geographic_applicability": geography,
        "technical_conditions": [_serialize(body, fact) for fact in facts if fact.kind not in SCOPE_KINDS],
        "cited_anchors": _cited_anchors(footnote, rows, [record for _, record in citations]),
        "plain_language": [
            _line(f"Type of clause: {types[0]['value']}.", [types[0]["excerpt"]]),
            *_scope_lines(geography, bands),
            *(_line(fact.plain, [body[fact.start : fact.end]]) for fact in facts),
        ],
        "unparsed_text": _unparsed(body, sentences, covered),
        "not_legal_advice": NOT_LEGAL_ADVICE,
    }


def _unique(matches: Sequence[re.Match[str]]) -> list[re.Match[str]]:
    """First match of each distinct text, in order."""
    first: dict[str, re.Match[str]] = {}
    for match in matches:
        first.setdefault(match.group(), match)
    return list(first.values())


def _cited_anchors(
    footnote: Footnote, rows: Sequence[Attachment], references: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The footnote itself, the Table rows that carry it, then what its text refers to (each once)."""
    anchors: list[dict[str, Any]] = [
        {
            "anchor": footnote.anchor,
            "kind": "this_footnote",
            "in_corpus": True,
            "source_page": footnote.source_page,
        }
    ]
    anchors += [
        {"anchor": anchor, "kind": "allocation_row", "in_corpus": True}
        for anchor in dict.fromkeys(row.allocation.anchor for row in rows)
    ]
    seen = {footnote.anchor}
    for reference in references:
        if reference["anchor"] not in seen:
            seen.add(reference["anchor"])
            anchors.append(reference)
    return anchors
