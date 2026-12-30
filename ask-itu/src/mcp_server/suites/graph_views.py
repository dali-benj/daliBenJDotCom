"""JSON records of Suite C: how documents, citations, conflicts and definitions appear in tool results.

Every record that an answer may cite carries an `anchor` and, where the ITU publishes one, a
`source_url` (REQ-FN-001). Excerpts are the verbatim reference lines stored at ingestion.
"""

from __future__ import annotations

from typing import Any

from .graph_conflicts import EdgeConflict, VersionDrift
from .graph_store import Citation, CitationGraph, Document, Hop
from .terms_compare import Definition, Variant

HOP_TITLE_CHARS = 80


def shorten(text: str, limit: int) -> str:
    """`text` cut to `limit` characters, with an ellipsis when something was removed."""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def document_record(graph: CitationGraph, document: Document) -> dict[str, Any]:
    """The full registry record of one document, with its edition history."""
    return {
        "anchor": document.doc_id,
        "doc_id": document.doc_id,
        "title": document.title,
        "sector": document.sector,
        "kind": document.kind,
        "status": document.status,
        "edition": document.in_force_edition,
        "edition_date": document.edition_date,
        "superseded_by": document.superseded_by,
        "ingested": document.ingested,
        "source_url": document.source_url,
        "editions": [
            {"edition": e.label, "edition_date": e.date, "status": e.status, "source_url": e.source_url}
            for e in graph.editions(document.doc_id)
        ],
    }


def hop_record(hop: Hop) -> dict[str, Any]:
    """One traced citation: the document reached, how far away it is and the citation that leads to it."""
    document, citation = hop.document, hop.citation
    return {
        "anchor": citation.anchor,
        "doc_id": document.doc_id,
        "title": shorten(document.title, HOP_TITLE_CHARS),
        "sector": document.sector,
        "kind": document.kind,
        "status": document.status,
        "edition": document.in_force_edition,
        "ingested": document.ingested,
        "hop": hop.hop,
        "via": hop.via,
        "ref_type": citation.ref_type,
        "cited_edition": citation.cited_edition,
        "cited_edition_status": citation.cited_edition_status,
        "source_url": document.source_url,
    }


def edge_conflict_record(graph: CitationGraph, conflict: EdgeConflict) -> dict[str, Any]:
    """A SUPERSEDED_REFERENCE or UNRESOLVED_REFERENCE item with its verbatim evidence."""
    citation = conflict.citation
    source, target = graph.require(citation.source), graph.require(citation.target)
    cited = graph.edition(target.doc_id, citation.cited_edition)
    return {
        "anchor": citation.anchor,
        "category": conflict.category,
        "severity": conflict.severity,
        "source": {
            "doc_id": source.doc_id,
            "status": source.status,
            "edition": source.in_force_edition,
            "source_url": source.source_url,
        },
        "target": _target_record(target),
        "cited_edition": citation.cited_edition,
        "cited_edition_status": citation.cited_edition_status,
        "cited_edition_date": citation.cited_edition_date,
        "cited_edition_url": cited.source_url if cited else None,
        "ref_type": citation.ref_type,
        "source_section": citation.source_section,
        "source_page": citation.source_page,
        "excerpt": citation.excerpt,
        "explanation": conflict.explanation,
    }


def drift_record(graph: CitationGraph, drift: VersionDrift) -> dict[str, Any]:
    """A VERSION_DRIFT item: one target, the editions cited and the documents that cite each."""
    return {
        "anchor": drift.target,
        "category": "VERSION_DRIFT",
        "severity": drift.severity,
        "target": _target_record(graph.require(drift.target)),
        "most_cited_edition": drift.baseline,
        "editions_cited": [
            {
                "cited_edition": use.edition,
                "cited_edition_status": use.status,
                "documents": len(use.documents),
                "cited_by": [_citing_record(citation) for citation in use.citations],
            }
            for use in drift.uses
        ],
        "data_quality_notes": list(drift.data_quality_notes),
        "explanation": drift.explanation,
    }


def ambiguous_note(citation: Citation) -> str:
    return (
        f"{citation.anchor}: the cited year matches several published editions of {citation.target} and the "
        "title does not settle which one is meant. Not counted as a conflict."
    )


def variant_record(graph: CitationGraph, variant: Variant) -> dict[str, Any]:
    """One verbatim definition text, how it differs from the reference text, and every clause that uses it."""
    return {
        "variant": variant.number,
        "is_reference": variant.is_reference,
        "divergence": variant.divergence,
        "similarity": variant.similarity,
        "definition_text": variant.text,
        "documents": len(variant.definitions),
        "diff": [{"op": d.op, "reference": d.reference, "variant": d.variant} for d in variant.diff],
        "definitions": [_definition_record(graph, definition) for definition in variant.definitions],
    }


def _definition_record(graph: CitationGraph, definition: Definition) -> dict[str, Any]:
    document = graph.require(definition.doc_id)
    return {
        "anchor": definition.anchor,
        "doc_id": definition.doc_id,
        "edition": document.in_force_edition,
        "clause_ref": definition.clause_ref,
        "term_display": definition.term_display,
        "defined_in": definition.defined_in,
        "source_page": definition.source_page,
        "source_url": document.source_url,
    }


def _target_record(target: Document) -> dict[str, Any]:
    return {
        "doc_id": target.doc_id,
        "status": target.status,
        "in_force_edition": target.in_force_edition,
        "source_url": target.source_url,
    }


def _citing_record(citation: Citation) -> dict[str, Any]:
    return {
        "anchor": citation.anchor,
        "doc_id": citation.source,
        "ref_type": citation.ref_type,
        "source_section": citation.source_section,
        "source_page": citation.source_page,
    }
