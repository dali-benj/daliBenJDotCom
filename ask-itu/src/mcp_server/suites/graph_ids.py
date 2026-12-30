"""Document identifier resolution for Suite C (REQ-FN-301..304).

Callers write identifiers loosely: "Y.3100", "itu-t y.3100", "Rec. ITU-T Y.3100", "M.2083-0",
"Report ITU-R M.2410", "ITU-T Y.3150 (2018)". This module maps them to the registry form used in
corpus.db ("ITU-T Y.3100", "ITU-R M.2083", "ITU-R Report M.2410").

ITU-R Recommendations and Reports share one number space, and the two sectors share series letters.
A short form that matches more than one registry document is reported as ambiguous, never guessed.
The registry form itself is always accepted, so an identifier returned by one tool works in the next.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from ..runtime import Runtime
from .graph_store import CitationGraph, Document, citation_graph

_CACHE_KEY = "conflict_mapper.document_index"
_SUGGESTIONS = 5

# Optional "Rec."/"Report", optional sector, optional "Rec."/"Report", series letters, number, then an
# edition suffix that is ignored: "-0", "/G.100", "(2018)", "(09/20)", "Cor.1", "Amd.2".
_LOOSE_ID = re.compile(
    r"""
    ^(?:(?P<lead>rec(?:ommendation)?|rep(?:ort)?)\.?\s+)?
    (?:(?P<sector>itu[-\s]?[rtd])\s+)?
    (?:(?P<mid>rec(?:ommendation)?|rep(?:ort)?)\.?\s+)?
    (?P<series>[a-z]{1,2})\s*\.\s*(?P<number>\d+(?:\.\d+)*)
    (?:-\d+)?
    (?:/[a-z]{1,2}\.\d+(?:\.\d+)*)?
    (?:\s*\([^)]*\))?
    (?:\s*(?:cor|amd)\.?\s*\d+(?:\s*\([^)]*\))?)?
    $""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True, slots=True)
class Resolution:
    """Outcome of resolving one identifier. Exactly one of the three states holds:

    * resolved:  `document` is set;
    * ambiguous: `candidates` lists two or more registry ids;
    * unknown:   neither; `suggestions` lists registry ids with the same number in another sector or
                 kind, or, for text that is not an ITU identifier, ids with a close spelling.
    """

    query: str
    document: Document | None = None
    candidates: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    assumed_report: bool = False  # a bare number was resolved to a Report because no Recommendation has it

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1


class DocumentIndex:
    """Lookup tables over the registry, built once per graph."""

    def __init__(self, graph: CitationGraph) -> None:
        self._by_lowercase_id: dict[str, Document] = {}
        self._by_number: dict[str, list[Document]] = {}
        for document in graph.documents():
            self._by_lowercase_id[document.doc_id.lower()] = document
            parsed = _LOOSE_ID.match(document.doc_id) if document.kind != "external" else None
            if parsed:
                self._by_number.setdefault(_number_key(parsed), []).append(document)

    def resolve(self, raw: str) -> Resolution:
        query = " ".join(raw.split())
        exact = self._by_lowercase_id.get(query.lower())
        if exact:
            return Resolution(query, document=exact)
        parsed = _LOOSE_ID.match(query)
        if not parsed:
            return Resolution(query, suggestions=self._close_ids(query))

        same_number = self._by_number.get(_number_key(parsed), [])
        sector = _sector(parsed)
        kind = _kind(parsed)
        matches = [
            d for d in same_number if (sector is None or d.sector == sector) and (kind is None or d.kind == kind)
        ]
        if len(matches) == 1:
            document = matches[0]
            return Resolution(query, document=document, assumed_report=kind is None and document.kind == "report")
        if matches:
            return Resolution(query, candidates=tuple(d.doc_id for d in matches))
        return Resolution(query, suggestions=tuple(d.doc_id for d in same_number)[:_SUGGESTIONS])

    def _close_ids(self, query: str) -> tuple[str, ...]:
        close = difflib.get_close_matches(query.lower(), list(self._by_lowercase_id), n=_SUGGESTIONS, cutoff=0.8)
        return tuple(self._by_lowercase_id[key].doc_id for key in close)


def document_index(runtime: Runtime) -> DocumentIndex:
    """The identifier index of this process, built on first use and kept in `runtime.cache`."""
    index = runtime.cache.get(_CACHE_KEY)
    if index is None:
        index = DocumentIndex(citation_graph(runtime))
        runtime.cache[_CACHE_KEY] = index
    return index


def _number_key(parsed: re.Match[str]) -> str:
    return f"{parsed['series']}.{parsed['number']}".upper()


def _sector(parsed: re.Match[str]) -> str | None:
    sector = parsed["sector"]
    return f"ITU-{sector[-1].upper()}" if sector else None


def _kind(parsed: re.Match[str]) -> str | None:
    word = (parsed["lead"] or parsed["mid"] or "").lower()
    if not word:
        return None
    return "report" if word.startswith("rep") else "recommendation"
