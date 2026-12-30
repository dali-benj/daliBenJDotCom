"""Edition resolution: which edition does a citation name, and what is its status? (REQ-FN-302)

This is what separates "cites a superseded edition" from "cites the edition in force". The
rules, each backed by a real case in the corpus:

1. ITU-R revision cited ("M.2150-2"): match the edition with that label, else "Unmatched".
2. Year with a component ("(2017) Corrigendum 1"): match the label "2017 Cor.1", else "Unmatched".
3. Year only: match the full editions approved in that year.
   * one match     -> that edition's status;
   * several       -> compare titles (Y.3112 has two 2018 editions with different titles);
                      if the title does not settle it, "Ambiguous", which is never a conflict;
   * none          -> "Unmatched" (Y.3100 "(2018)": only a corrigendum was approved in 2018).
4. No revision and no year: the citation means "the current edition"; nothing is resolved.
5. The target has no edition history (external documents, unknown documents): the edition is
   stored as cited and its status stays NULL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .manifest import Document, Edition
from .rec_common import Citation

AMBIGUOUS = "Ambiguous"
UNMATCHED = "Unmatched"


@dataclass(frozen=True)
class ResolvedEdition:
    cited_edition: str | None  # normalized: "2017", "2017 Cor.1", "M.2150-2"; None when undated
    status: str | None  # 'In Force' | 'Superseded' | 'Withdrawn' | AMBIGUOUS | UNMATCHED | None
    date: str | None  # "YYYY-MM" of the matched edition


def resolve_edition(citation: Citation, target: Document | None) -> ResolvedEdition:
    as_cited = cited_label(citation)
    if as_cited is None:
        return ResolvedEdition(None, None, None)
    editions = target.stored_editions if target else ()
    if not editions:
        return ResolvedEdition(as_cited, None, None)
    if citation.revision or citation.component:
        match = next((e for e in editions if e.cite_as == as_cited), None)
        return _matched(as_cited, match) if match else ResolvedEdition(as_cited, UNMATCHED, None)
    return _resolve_year(citation, target, editions)


def cited_label(citation: Citation) -> str | None:
    """The edition as the citation writes it, in the normalized form of standards_editions.edition_label."""
    if citation.revision:
        return citation.revision
    if citation.year and citation.component:
        return f"{citation.year} {citation.component}"
    return citation.year


def _resolve_year(citation: Citation, target: Document, editions: tuple[Edition, ...]) -> ResolvedEdition:
    year = citation.year
    candidates = [e for e in editions if e.is_base and (e.date or "").startswith(year)]
    if not candidates:
        return ResolvedEdition(year, UNMATCHED, None)
    if len(candidates) == 1:
        match = candidates[0]
        # An ITU-R edition is named by its revision even when the citation gives only the year,
        # so "ITU-R M.2083 (2015)" and "ITU-R M.2083-0 (2015)" are stored as the same edition.
        return _matched(match.cite_as if target.sector == "ITU-R" else year, match)
    by_title = [e for e in candidates if _same_title(citation.title, e.title or target.title)]
    if len(by_title) == 1:
        return _matched(year, by_title[0])
    return ResolvedEdition(year, AMBIGUOUS, None)


def _matched(label: str, edition: Edition) -> ResolvedEdition:
    return ResolvedEdition(label, edition.stored_status, edition.date)


def _same_title(cited: str | None, official: str | None) -> bool:
    return bool(cited and official) and _title_key(cited) == _title_key(official)


def _title_key(title: str) -> str:
    """Titles compared without case, punctuation or hyphens ("High level" equals "High-level")."""
    return re.sub(r"\W+", " ", title.lower()).strip()
