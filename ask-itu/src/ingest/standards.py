"""Standards graph assembly: node registry, edition history, citation edges, definitions.

Implements the Recommendation half of REQ-FN-305 and the integrity rule REQ-DB-003: every edge
and definition points at a node that exists. Nodes come from the manifest; a document that a
PDF cites but the manifest does not list still gets a node, with status "Unknown", so no
citation is dropped and no foreign key dangles.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .editions import resolve_edition
from .manifest import Document, Manifest
from .rec_common import Citation, Definition, RecExtraction
from .rec_itur import parse_itu_r
from .rec_itut import parse_itu_t, reference_key_to_doc_id


class IngestError(RuntimeError):
    """An input file is missing or is not the file the manifest names."""


@dataclass(frozen=True)
class NodeRow:
    doc_id: str
    sector: str
    title: str
    edition_date: str | None
    status: str
    source_url: str | None
    node_kind: str
    in_force_edition: str | None
    ingested: int


@dataclass(frozen=True)
class EditionRow:
    doc_id: str
    edition_label: str
    edition_date: str | None
    status: str
    source_url: str | None


@dataclass(frozen=True)
class EdgeRow:
    source_doc_id: str
    target_doc_id: str
    cited_edition: str | None
    cited_edition_status: str | None
    cited_edition_date: str | None
    ref_type: str
    source_section: str
    excerpt: str
    source_page: str


@dataclass(frozen=True)
class DefinitionRow:
    term_normalized: str
    term_display: str
    doc_id: str
    clause_ref: str
    definition_text: str
    defined_in: str | None
    source_page: str


@dataclass
class StandardsData:
    nodes: list[NodeRow] = field(default_factory=list)
    editions: list[EditionRow] = field(default_factory=list)
    edges: list[EdgeRow] = field(default_factory=list)
    definitions: list[DefinitionRow] = field(default_factory=list)
    flags: dict[str, list[str]] = field(default_factory=dict)  # per source document
    unknown_targets: list[str] = field(default_factory=list)  # cited but absent from the manifest
    editions_not_stored: list[str] = field(default_factory=list)  # manifest editions without cite_as


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, sha256: str, what: str) -> None:
    """The build reads only files whose hash matches the manifest, so two machines parse the same bytes."""
    if not path.is_file():
        raise IngestError(f"{what} is missing: {path.name}. Fetch it with `python -m ingest.fetch_corpus`.")
    if file_sha256(path) != sha256:
        raise IngestError(f"{what} does not match the SHA-256 in the manifest: {path.name}.")


def parse_recommendations(manifest: Manifest, recs_dir: Path) -> dict[str, RecExtraction]:
    """Parse every ingested Recommendation PDF, keyed by doc_id, in manifest order."""
    extractions: dict[str, RecExtraction] = {}
    for doc in manifest.documents:
        path = recs_dir / doc.local_file
        require_file(path, doc.sha256, f"PDF of {doc.doc_id}")
        with pymupdf.open(path) as pdf:
            extractions[doc.doc_id] = parse_itu_t(pdf) if doc.sector == "ITU-T" else parse_itu_r(pdf, doc.doc_id)
    return extractions


def build_standards(manifest: Manifest, extractions: dict[str, RecExtraction]) -> StandardsData:
    """Turn the manifest and the parsed documents into table rows. Pure: no file access."""
    data = StandardsData()
    documents = {doc.doc_id: doc for doc in manifest.all_documents}
    aliases = manifest.alias_index()
    for doc in sorted(documents.values(), key=lambda d: d.doc_id):
        data.nodes.append(_node_row(doc))
        for edition in doc.editions:
            if edition.stored_status:
                data.editions.append(
                    EditionRow(doc.doc_id, edition.cite_as, edition.date, edition.stored_status, doc.edition_url(edition))
                )
            else:
                data.editions_not_stored.append(f"{doc.doc_id}: {edition.label} ({edition.status})")
    unknown: dict[str, NodeRow] = {}
    for source_id, extraction in extractions.items():
        data.flags[source_id] = list(extraction.flags)
        seen: set[tuple[str, str | None, str]] = set()
        for citation in extraction.citations:
            target_id = aliases.get(citation.target_key, citation.target_key)
            if target_id == source_id:
                continue
            if target_id not in documents:
                unknown.setdefault(target_id, _unknown_node(target_id, citation))
            resolved = resolve_edition(citation, documents.get(target_id))
            key = (target_id, resolved.cited_edition, citation.ref_type)
            if key in seen:
                continue
            seen.add(key)
            data.edges.append(
                EdgeRow(
                    source_doc_id=source_id,
                    target_doc_id=target_id,
                    cited_edition=resolved.cited_edition,
                    cited_edition_status=resolved.status,
                    cited_edition_date=resolved.date,
                    ref_type=citation.ref_type,
                    source_section=citation.section,
                    excerpt=citation.excerpt,
                    source_page=str(citation.page),
                )
            )
        data.definitions.extend(_definition_row(source_id, d, aliases) for d in extraction.definitions)
    data.nodes.extend(unknown[doc_id] for doc_id in sorted(unknown))
    data.unknown_targets = sorted(unknown)
    return data


def _node_row(doc: Document) -> NodeRow:
    return NodeRow(
        doc_id=doc.doc_id,
        sector=doc.sector,
        title=doc.title,
        edition_date=doc.edition_date,
        status=doc.status,
        source_url=doc.source_url,
        node_kind=doc.node_kind,
        in_force_edition=doc.in_force_edition,
        ingested=1 if doc.ingested else 0,
    )


def _unknown_node(doc_id: str, citation: Citation) -> NodeRow:
    is_itu = doc_id.startswith(("ITU-R ", "ITU-T ")) and citation.target_kind != "external"
    sector = doc_id[:5] if is_itu else "External"
    return NodeRow(
        doc_id=doc_id,
        sector=sector,
        title=citation.title or doc_id,
        edition_date=None,
        status="Unknown",
        source_url=None,
        node_kind=citation.target_kind,
        in_force_edition=None,
        ingested=0,
    )


def _definition_row(doc_id: str, definition: Definition, aliases: dict[str, str]) -> DefinitionRow:
    defined_in = None
    if definition.source_key:
        defined_in = _canonical(definition.source_key, aliases)
    elif definition.based_on:
        # Not a quotation: the document words its own definition after another one.
        defined_in = f"Based on {_canonical(definition.based_on, aliases)}"
    return DefinitionRow(
        term_normalized=definition.term_normalized,
        term_display=definition.term,
        doc_id=doc_id,
        clause_ref=definition.clause_ref,
        definition_text=definition.text,
        defined_in=defined_in,
        source_page=str(definition.page),
    )


def _canonical(key: str, aliases: dict[str, str]) -> str:
    doc_id = reference_key_to_doc_id(key)
    return aliases.get(doc_id, doc_id)
