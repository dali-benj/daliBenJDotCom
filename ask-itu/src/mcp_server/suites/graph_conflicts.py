"""Conflict rules of the Cross-Standard Conflict Mapper (REQ-FN-302).

The rules read only what ingestion resolved and stored: the publication status of each document
and, per citation, the cited edition and the status of that edition. Nothing is inferred here.

SUPERSEDED_REFERENCE  A document In Force cites a document, or a dated edition of a document, whose
                      status is Superseded or Withdrawn. Critical when the citation is normative,
                      warning when it is informative.
VERSION_DRIFT         Within the queried citations, one target is cited with two or more different
                      editions, or with an edition that matches no published edition ("Unmatched").
                      Warning. Undated citations take no part.
UNRESOLVED_REFERENCE  A normative citation of a document the gateway cannot check: absent from the
                      registry ("Unknown") or not an ITU Recommendation or Report ("External"). Info.

A cited year that matches several editions without a decisive title ("Ambiguous") is listed as a
note and is never a conflict.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .graph_store import Citation, CitationGraph, Document, citation_order

Category = Literal["SUPERSEDED_REFERENCE", "VERSION_DRIFT", "UNRESOLVED_REFERENCE"]
Severity = Literal["critical", "warning", "info", "none"]

SEVERITY_RANK: dict[str, int] = {"critical": 0, "warning": 1, "info": 2, "none": 3}

_OUTDATED = frozenset({"Superseded", "Withdrawn"})
_UNVERIFIABLE = frozenset({"Unknown", "External"})


@dataclass(frozen=True, slots=True)
class EdgeConflict:
    """A conflict carried by one citation."""

    category: Category
    severity: Severity
    citation: Citation
    explanation: str


@dataclass(frozen=True, slots=True)
class EditionUse:
    """One edition of a drifting target and the citations that name it."""

    edition: str
    status: str | None
    citations: tuple[Citation, ...]

    @property
    def documents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.source for c in self.citations))


@dataclass(frozen=True, slots=True)
class VersionDrift:
    """One target cited with different editions. `baseline` is the edition most documents cite."""

    target: str
    uses: tuple[EditionUse, ...]
    baseline: str | None
    explanation: str
    data_quality_notes: tuple[str, ...]

    @property
    def severity(self) -> Severity:
        return "warning"

    @property
    def first_source(self) -> str:
        """Lowest identifier among the citing documents; places the drift among conflicts sorted by source."""
        return min(citation.source for use in self.uses for citation in use.citations)

    @property
    def drifting(self) -> tuple[Citation, ...]:
        """Citations that name an edition other than the baseline."""
        return tuple(c for use in self.uses if use.edition != self.baseline for c in use.citations)


@dataclass(frozen=True, slots=True)
class ConflictReport:
    superseded: tuple[EdgeConflict, ...]
    drifts: tuple[VersionDrift, ...]
    unresolved: tuple[EdgeConflict, ...]
    ambiguous: tuple[Citation, ...]

    def edge_labels(self) -> dict[int, tuple[Category, Severity]]:
        """The single label each conflicting citation carries in the graph view, by citation id.

        A citation can match several rules; the most severe wins, and SUPERSEDED_REFERENCE wins a tie.
        """
        labels: dict[int, tuple[Category, Severity]] = {}
        for conflict in self.unresolved:
            labels[conflict.citation.id] = (conflict.category, conflict.severity)
        for drift in self.drifts:
            for citation in drift.drifting:
                labels[citation.id] = ("VERSION_DRIFT", drift.severity)
        for conflict in self.superseded:
            labels[conflict.citation.id] = (conflict.category, conflict.severity)
        return labels


def analyse(graph: CitationGraph, citations: Iterable[Citation]) -> ConflictReport:
    """Apply the three rules to `citations`, the edges of the queried subgraph."""
    edges = sorted(citations, key=citation_order)
    superseded = [conflict for edge in edges if (conflict := _superseded(graph, edge))]
    unresolved = [conflict for edge in edges if (conflict := _unresolved(graph, edge))]
    return ConflictReport(
        superseded=tuple(sorted(superseded, key=_edge_conflict_order)),
        drifts=tuple(_drifts(graph, edges)),
        unresolved=tuple(sorted(unresolved, key=_edge_conflict_order)),
        ambiguous=tuple(e for e in edges if e.cited_edition_status == "Ambiguous"),
    )


def _edge_conflict_order(conflict: EdgeConflict) -> tuple[int, str, str, int]:
    citation = conflict.citation
    return (SEVERITY_RANK[conflict.severity], citation.source, citation.target, citation.id)


# ---- SUPERSEDED_REFERENCE ----------------------------------------------------------------


def _superseded(graph: CitationGraph, citation: Citation) -> EdgeConflict | None:
    source, target = graph.require(citation.source), graph.require(citation.target)
    if source.status != "In Force":
        return None
    kind = "a normative" if citation.normative else "an informative"
    if target.status in _OUTDATED:
        successor = f", superseded by {target.superseded_by}" if target.superseded_by else ""
        explanation = (
            f"{source.doc_id} is In Force and cites {target.doc_id} as {kind} reference; "
            f"the registry status of {target.doc_id} is {target.status}{successor}."
        )
    elif citation.cited_edition_status in _OUTDATED:
        explanation = (
            f"{source.doc_id} is In Force and cites edition {citation.cited_edition} of {target.doc_id} as {kind} "
            f"reference; that edition is {citation.cited_edition_status} and {_in_force_clause(target)}."
        )
    else:
        return None
    severity: Severity = "critical" if citation.normative else "warning"
    return EdgeConflict("SUPERSEDED_REFERENCE", severity, citation, explanation)


def _in_force_clause(target: Document) -> str:
    if target.in_force_edition:
        return f"the edition in force is {target.in_force_edition}"
    return "the registry names no edition in force"


# ---- UNRESOLVED_REFERENCE ----------------------------------------------------------------


def _unresolved(graph: CitationGraph, citation: Citation) -> EdgeConflict | None:
    target = graph.require(citation.target)
    if not citation.normative or target.status not in _UNVERIFIABLE:
        return None
    if target.status == "External":
        reason = f"{target.doc_id} is not an ITU Recommendation or Report, so the gateway cannot verify that it is current"
    else:
        reason = f"{target.doc_id} is absent from the registry of this corpus, so its status is unknown"
    explanation = f"{citation.source} cites {target.doc_id} as a normative reference; {reason}."
    return EdgeConflict("UNRESOLVED_REFERENCE", "info", citation, explanation)


# ---- VERSION_DRIFT -----------------------------------------------------------------------


def _drifts(graph: CitationGraph, edges: list[Citation]) -> list[VersionDrift]:
    dated: dict[str, dict[str, list[Citation]]] = {}
    for citation in edges:
        if citation.cited_edition is not None:
            dated.setdefault(citation.target, {}).setdefault(citation.cited_edition, []).append(citation)
    drifts = []
    for target in sorted(dated):
        uses = tuple(
            EditionUse(edition, group[0].cited_edition_status, tuple(group))
            for edition, group in sorted(dated[target].items())
        )
        unmatched = [use for use in uses if use.status == "Unmatched"]
        if len(uses) > 1 or unmatched:
            drifts.append(_drift(graph, target, uses, unmatched))
    return drifts


def _drift(graph: CitationGraph, target: str, uses: tuple[EditionUse, ...], unmatched: list[EditionUse]) -> VersionDrift:
    cited = "; ".join(f"{use.edition} by {_count(len(use.documents), 'document')}" for use in uses)
    verb = "is" if len(uses) == 1 else "are"
    published = ", ".join(e.label for e in graph.editions(target))
    notes = tuple(
        f"{', '.join(use.documents)} {'cites' if len(use.documents) == 1 else 'cite'} {target} ({use.edition}); "
        f"no published edition of {target} matches "
        f"{use.edition}. Published editions: {published}. The cited year may be a mistake in the citing document."
        for use in unmatched
    )
    return VersionDrift(
        target=target,
        uses=uses,
        baseline=_baseline(uses),
        explanation=f"{_count(len(uses), 'edition')} of {target} {verb} cited in the queried scope: {cited}.",
        data_quality_notes=notes,
    )


def _baseline(uses: tuple[EditionUse, ...]) -> str | None:
    """Edition cited by the most documents. Ties go to the edition in force, then to the latest one.

    An edition that matches nothing published is never the baseline.
    """
    published = [use for use in uses if use.status != "Unmatched"]
    if not published:
        return None
    best = max(
        published,
        key=lambda use: (
            len(use.documents),
            use.status == "In Force",
            use.citations[0].cited_edition_date or "",
            use.edition,
        ),
    )
    return best.edition


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
