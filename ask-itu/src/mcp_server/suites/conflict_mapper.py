"""Suite C, the Cross-Standard Conflict Mapper: four tools over the standards citation graph.

Implements REQ-FN-301 (trace_normative_refs), REQ-FN-302 (detect_standard_conflicts), REQ-FN-303
(compare_term_definitions), REQ-FN-304 (get_conflict_subgraph), REQ-SW-006 (citation graph loaded
into memory when the suite is registered) and REQ-PF-001 (no SQL per call: every tool reads
in-memory structures).

This module validates arguments, shapes envelopes and keeps results under the payload limit. The
work is done in the helper modules next to it:

* graph_store     the repository over corpus.db (documents, editions, citations, traversal);
* graph_ids       loose document identifiers to registry identifiers;
* graph_conflicts the three conflict rules;
* graph_subgraph  the graph JSON of the frontend and its size plan;
* graph_views     the JSON records;
* terms_compare   term lookup and the deterministic definition comparison.

Deviations from the SRS and SAD, decided on the real corpus of 2026-12-29:

* The graph is a `networkx.MultiDiGraph`, not a `DiGraph`: a document cites another more than once
  with different editions, and each citation is evidence of its own.
* Conflicts are decided per cited edition, not only per document. Every ITU document in the registry
  is In Force; the superseded references of the corpus are citations of superseded editions.
* UNRESOLVED_REFERENCE means "the gateway cannot verify the target" (status Unknown or External),
  not "the target PDF is not parsed": 67 normative citations point to ITU documents that are not
  parsed but have a verified status, and flagging them would bury the real findings.
* trace_normative_refs follows normative citations only. The informative (bibliography) citations
  of the traced document are returned at hop 1, labelled, and are not followed.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import Field

from ..governance import (
    Envelope,
    GatewayError,
    GovernedMCPServer,
    Provenance,
    VerificationStatus,
    envelope,
    serialized_size,
)
from ..runtime import get_runtime
from .graph_conflicts import SEVERITY_RANK, analyse
from .graph_ids import DocumentIndex, Resolution, document_index
from .graph_store import CitationGraph, Direction, Document, Hop, citation_graph
from .graph_subgraph import SubgraphPlan, empty_graph
from .graph_views import (
    ambiguous_note,
    document_record,
    drift_record,
    edge_conflict_record,
    hop_record,
    variant_record,
)
from .terms_compare import SIMILARITY_METHOD, TermIndex, compare, overall_divergence, term_index

logger = logging.getLogger("one_itu.conflict_mapper")

_REGISTRY = "ITU standards registry of the v1 corpus"
_MARGIN_BYTES = 2048   # kept free under the payload limit, so that the governance layer never cuts a result
_MAX_ANCHORS = 80
_TERMS_LISTED = 60
_DIRECTIONS: tuple[Direction, ...] = ("outbound", "inbound")
_CATEGORIES = ("SUPERSEDED_REFERENCE", "VERSION_DRIFT", "UNRESOLVED_REFERENCE")
_SUBGRAPH_ORDER = (
    "seed documents, conflict edges, parsed documents, normative citations, informative citations, each with "
    "the citations that link it to a seed"
)

DocId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=80,
        description=(
            "Document identifier, e.g. 'ITU-T Y.3100', 'Y.3100', 'ITU-R M.2083', 'M.2083-0' or "
            "'Report ITU-R M.2410'. An edition suffix is ignored."
        ),
    ),
]


# --------------------------------------------------------------------------------------
# Shared context: corpus access, identifier resolution, provenance, payload budget
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Corpus:
    """What one tool call needs from the process-wide runtime."""

    graph: CitationGraph
    ids: DocumentIndex
    terms: TermIndex
    status_date: str   # day the publication statuses were read from the ITU pages
    byte_budget: int   # largest serialized envelope a tool may return

    @property
    def status_notice(self) -> str:
        return (
            f"Publication statuses and editions in force are as printed on the ITU pages on {self.status_date}; "
            "later changes are not reflected."
        )

    def provenance(self, documents: str, anchors: Iterable[str | None], status: VerificationStatus) -> Provenance:
        unique = dict.fromkeys(anchor for anchor in anchors if anchor)
        return Provenance(
            source_system="ITU_STANDARDS_GRAPH",
            document_or_endpoint=documents,
            edition_or_fetched_utc=self.status_date,
            exact_anchors=list(unique)[:_MAX_ANCHORS],
            cache_status="LOCAL_CORPUS",
            verification_status=status,
        )

    def boundary(self) -> dict[str, Any]:
        """What the v1 corpus holds, returned whenever a request falls outside it."""
        documents = self.graph.documents()
        parsed = [d.doc_id for d in documents if d.ingested]
        return {
            "description": (
                f"The v1 corpus parses {len(parsed)} Recommendations in full. {len(documents) - len(parsed)} further "
                "documents are known only as citation targets (reference-only)."
            ),
            "ingested_recommendations": parsed,
            "reference_only_documents": len(documents) - len(parsed),
            "status_checked_utc": self.status_date,
        }


@dataclass(frozen=True, slots=True)
class _Seeds:
    """The documents a call names, after identifier resolution."""

    documents: tuple[Document, ...]
    unknown: tuple[Resolution, ...]
    notices: tuple[str, ...]

    @property
    def doc_ids(self) -> list[str]:
        return [document.doc_id for document in self.documents]

    @property
    def names(self) -> str:
        return ", ".join(self.doc_ids)

    @property
    def status(self) -> VerificationStatus:
        """VERIFIED_EXACT only when every named document was found and its PDF was parsed."""
        complete = not self.unknown and all(document.ingested for document in self.documents)
        return "VERIFIED_EXACT" if complete else "PARTIAL_MATCH"

    def anchors(self) -> list[str | None]:
        return [*self.doc_ids, *(document.source_url for document in self.documents)]


def _corpus() -> _Corpus:
    runtime = get_runtime()
    meta = runtime.corpus_meta
    limit = runtime.settings.max_payload_bytes
    return _Corpus(
        graph=citation_graph(runtime),
        ids=document_index(runtime),
        terms=term_index(runtime),
        status_date=meta.get("status_checked_utc") or meta.get("built_utc", "unknown"),
        byte_budget=limit - min(_MARGIN_BYTES, limit // 8),
    )


def _resolve(corpus: _Corpus, raw_ids: Sequence[str], field: str) -> _Seeds:
    """Map the identifiers of a call to registry documents, without duplicates and in the order given."""
    documents: dict[str, Document] = {}
    unknown: list[Resolution] = []
    notices: list[str] = []
    for position, raw in enumerate(raw_ids):
        resolution = corpus.ids.resolve(raw)
        if resolution.ambiguous:
            raise _ambiguous(corpus, resolution, field if field == "doc_id" else f"{field}.{position}")
        document = resolution.document
        if document is None:
            unknown.append(resolution)
        elif document.doc_id not in documents:
            documents[document.doc_id] = document
            notices.extend(_resolution_notices(resolution, document))
    if unknown and documents:
        missing = ", ".join(f"'{r.query}'" for r in unknown)
        notices.append(f"Not in the registry and left out: {missing}. See data.unresolved_doc_ids.")
    return _Seeds(tuple(documents.values()), tuple(unknown), tuple(notices))


def _resolution_notices(resolution: Resolution, document: Document) -> list[str]:
    notices = []
    if resolution.assumed_report:
        notices.append(
            f"'{resolution.query}' was read as {document.doc_id}. ITU-R Reports and Recommendations share one "
            "number space, and the registry holds no Recommendation with this number."
        )
    if not document.ingested:
        external = document.kind == "external"
        what = "is not an ITU Recommendation or Report" if external else "is reference-only in the v1 corpus"
        notices.append(
            f"{document.doc_id} {what}: its text was not parsed, so the citations it makes are not known. "
            "Citations of it by the parsed documents are."
        )
    return notices


def _ambiguous(corpus: _Corpus, resolution: Resolution, field: str) -> GatewayError:
    candidates = ", ".join(resolution.candidates)
    message = f"'{resolution.query}' matches {len(resolution.candidates)} documents in the registry: {candidates}."
    return GatewayError(
        "VALIDATION_ERROR",
        message,
        hint=f"Call again with one of these identifiers: {candidates}.",
        details=[{"field": field, "rule": "ambiguous_document_id", "message": message}],
        provenance=corpus.provenance(_REGISTRY, [], "NOT_FOUND"),
    )


def _unknown_documents(corpus: _Corpus, unknown: Sequence[Resolution]) -> dict[str, Any]:
    """Data keys that report identifiers the registry does not hold. No citation data is invented for them."""
    return {
        "unresolved_doc_ids": [{"input": r.query, "suggestions": list(r.suggestions)} for r in unknown],
        "corpus_boundary": corpus.boundary(),
    }


def _not_found(corpus: _Corpus, seeds: _Seeds, empty: dict[str, Any]) -> Envelope:
    """NOT_FOUND envelope for a call in which no identifier is in the registry. `empty` is the tool's empty result."""
    missing = ", ".join(f"'{r.query}'" for r in seeds.unknown)
    message = f"No document in the registry matches {missing}. Nothing is returned for it."
    return envelope(
        data={**empty, "message": message, **_unknown_documents(corpus, seeds.unknown)},
        total_available=0,
        provenance=corpus.provenance(_REGISTRY, [], "NOT_FOUND"),
        notices=["Outside the v1 corpus: the gateway holds no verified data for this request."],
    )


def _fits(result: Envelope, byte_budget: int) -> bool:
    return serialized_size(result.model_dump(mode="json")) <= byte_budget


def _fit(count: int, build: Callable[[int], Envelope], byte_budget: int) -> Envelope:
    """Envelope built from the longest prefix of `count` prioritized records that fits `byte_budget`.

    `build(n)` returns the envelope for the first n records. Its size grows with n, so the prefix is
    found by bisection. Doing this here, not in the generic truncation of the governance layer,
    keeps `provenance.exact_anchors` and the notices in step with the records actually returned.
    """
    complete = build(count)
    if _fits(complete, byte_budget):
        return complete
    low, high = 0, count - 1
    while low < high:
        middle = (low + high + 1) // 2
        if _fits(build(middle), byte_budget):
            low = middle
        else:
            high = middle - 1
    return build(low)


def _mark_truncated(result: Envelope, truncated: bool) -> Envelope:
    return result.model_copy(update={"truncated": True}) if truncated else result


# --------------------------------------------------------------------------------------
# trace_normative_refs (REQ-FN-301)
# --------------------------------------------------------------------------------------

_Traced = tuple[Direction, Hop]


def _trace_priority(traced: _Traced) -> tuple[bool, int, int, str, int]:
    """The normative chain first, nearest hop first, outbound before inbound; informative citations last."""
    direction, hop = traced
    return (not hop.citation.normative, hop.hop, _DIRECTIONS.index(direction), hop.document.doc_id, hop.citation.id)


def _direction_counts(hops: list[Hop], returned: int) -> dict[str, int]:
    normative = sum(hop.citation.normative for hop in hops)
    return {
        "citations": len(hops),
        "normative": normative,
        "informative": len(hops) - normative,
        "documents": len({hop.document.doc_id for hop in hops}),
        "returned": returned,
    }


def _trace_envelope(corpus: _Corpus, seeds: _Seeds, depth: int, ranked: list[_Traced], kept: int) -> Envelope:
    root = seeds.documents[0]
    shown = ranked[:kept]
    data: dict[str, Any] = {"document": document_record(corpus.graph, root), "depth": depth, "counts": {}}
    for direction in _DIRECTIONS:
        hops = [hop for d, hop in ranked if d == direction]
        records = [hop_record(hop) for d, hop in shown if d == direction]
        data["counts"][direction] = _direction_counts(hops, len(records))
        data[direction] = records

    notices = [corpus.status_notice, *seeds.notices]
    informative = sum(not hop.citation.normative for _, hop in ranked)
    if informative:
        notices.append(
            f"{informative} of the {len(ranked)} citations are informative (bibliography or related documents). They "
            f"are listed for {root.doc_id} itself, after the normative ones, and are not followed to further hops."
        )
    if kept < len(ranked):
        notices.append(
            f"{kept} of {len(ranked)} citations are returned to stay under the payload limit: normative before "
            "informative, nearest hops first. data.counts has the full numbers. Use a smaller depth for a complete list."
        )
    anchors = [*seeds.anchors(), *(hop.citation.anchor for _, hop in shown), *(hop.document.doc_id for _, hop in shown)]
    result = envelope(
        data=data,
        total_available=len(ranked),
        provenance=corpus.provenance(root.doc_id, anchors, seeds.status),
        notices=notices,
    )
    return _mark_truncated(result, kept < len(ranked))


# --------------------------------------------------------------------------------------
# detect_standard_conflicts (REQ-FN-302)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ConflictScan:
    """Conflicts found for a set of seed documents."""

    scope: dict[str, Any]
    items: list[dict[str, Any]]   # conflict records: critical first, then by citing document, then by target
    notes: list[str]              # ambiguous citations, which are not conflicts


def _scan_conflicts(graph: CitationGraph, seed_ids: list[str]) -> _ConflictScan:
    """Apply the conflict rules to the seed documents and the documents they cite directly.

    SUPERSEDED_REFERENCE and UNRESOLVED_REFERENCE are reported for citations the seed documents make.
    VERSION_DRIFT is reported across the whole scope, so that a seed and a document it cites are
    seen to disagree about a third one.
    """
    documents = {*seed_ids, *(citation.target for seed in seed_ids for citation in graph.outbound(seed))}
    citations = graph.citations_among(documents)
    report = analyse(graph, citations)
    keyed = [
        ((SEVERITY_RANK[c.severity], c.citation.source, c.citation.target), edge_conflict_record(graph, c))
        for c in (*report.superseded, *report.unresolved)
        if c.citation.source in seed_ids
    ]
    keyed += [((SEVERITY_RANK[d.severity], d.first_source, d.target), drift_record(graph, d)) for d in report.drifts]
    keyed.sort(key=lambda pair: pair[0])
    return _ConflictScan(
        scope={
            "seed_doc_ids": seed_ids,
            "rule": "the named documents plus the documents they cite directly",
            "documents": len(documents),
            "citations": len(citations),
        },
        items=[record for _, record in keyed],
        notes=[ambiguous_note(c) for c in report.ambiguous if c.source in seed_ids],
    )


def _conflict_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "conflicts": len(items),
        "by_category": {category: sum(item["category"] == category for item in items) for category in _CATEGORIES},
        "by_severity": {
            severity: sum(item["severity"] == severity for item in items) for severity in ("critical", "warning", "info")
        },
    }


def _conflicts_envelope(corpus: _Corpus, seeds: _Seeds, scan: _ConflictScan, kept: int) -> Envelope:
    items, shown = scan.items, scan.items[:kept]
    data = {"scope": scan.scope, "summary": _conflict_summary(items), "conflicts": shown, "notes": scan.notes}
    if not items:
        data["message"] = (
            f"No SUPERSEDED_REFERENCE, VERSION_DRIFT or UNRESOLVED_REFERENCE was found in the "
            f"{scan.scope['citations']} citations among {seeds.names} and the documents they cite."
        )
    if seeds.unknown:
        data.update(_unknown_documents(corpus, seeds.unknown))

    notices = [corpus.status_notice, *seeds.notices]
    if kept < len(items):
        notices.append(
            f"{kept} of {len(items)} conflicts are returned to stay under the payload limit, most severe first. "
            "data.summary counts all of them. Call again with fewer documents for the rest."
        )
    anchors = [
        *seeds.anchors(),
        *(item["anchor"] for item in shown),
        *(item["target"]["source_url"] for item in shown),
    ]
    result = envelope(
        data=data,
        total_available=len(items),
        provenance=corpus.provenance(seeds.names, anchors, seeds.status),
        notices=notices,
    )
    return _mark_truncated(result, kept < len(items))


# --------------------------------------------------------------------------------------
# compare_term_definitions (REQ-FN-303)
# --------------------------------------------------------------------------------------


_DEFINITIONS = "Definitions clauses of the parsed Recommendations"


def _term_not_found(corpus: _Corpus, query: str, closest: Sequence[str]) -> Envelope:
    terms = corpus.terms.terms()
    return envelope(
        data={
            "query": query,
            "message": f"No parsed Recommendation defines '{query}'. No definition is returned.",
            "closest_terms": list(closest),
            "available_terms": terms[:_TERMS_LISTED],
            "available_terms_total": len(terms),
            "corpus_boundary": corpus.boundary(),
        },
        total_available=0,
        provenance=corpus.provenance(_DEFINITIONS, [], "NOT_FOUND"),
        notices=["Outside the v1 corpus: only terms defined in clause 3 of the parsed Recommendations are held."],
    )


def _term_candidates(corpus: _Corpus, query: str, candidates: Sequence[str]) -> Envelope:
    listed = [
        {
            "term": term,
            "documents": len(corpus.terms.definitions(term)),
            "distinct_texts": len(compare(corpus.terms.definitions(term))),
        }
        for term in candidates
    ]
    message = f"'{query}' is not a defined term. {len(listed)} defined terms match it in part; call again with one of them."
    return envelope(
        data={"query": query, "match": "partial", "message": message, "candidate_terms": listed},
        total_available=len(listed),
        provenance=corpus.provenance(_DEFINITIONS, [], "PARTIAL_MATCH"),
        notices=["No definition text is returned for a partial match with several candidates."],
    )


def _term_comparison(corpus: _Corpus, query: str, term: str, exact: bool) -> Envelope:
    definitions = corpus.terms.definitions(term)
    variants = compare(definitions)
    documents = list(dict.fromkeys(d.doc_id for d in definitions))
    data = {
        "term": definitions[0].term_display,
        "term_normalized": term,
        "query": query,
        "match": "exact" if exact else "partial",
        "documents": len(documents),
        "distinct_texts": len(variants),
        "divergence": overall_divergence(variants) if len(definitions) > 1 else "single_definition",
        "attributed_sources": sorted({d.defined_in for d in definitions if d.defined_in}),
        "method": SIMILARITY_METHOD,
        "variants": [variant_record(corpus.graph, variant) for variant in variants],
    }
    notices = [
        "Definition texts are verbatim from clause 3 of each Recommendation; notes under a definition are not included."
    ]
    if not exact:
        notices.append(f"'{query}' is not a defined term; '{term}' is the only defined term that matches it in part.")
    if len(definitions) == 1:
        notices.append("One parsed document defines this term, so there is nothing to compare.")
    anchors = [
        *(d.anchor for variant in variants for d in variant.definitions),
        *(corpus.graph.require(doc_id).source_url for doc_id in documents),
    ]
    return envelope(
        data=data,
        total_available=len(definitions),
        provenance=corpus.provenance(
            f"Definitions clauses of {', '.join(documents)}", anchors, "VERIFIED_EXACT" if exact else "PARTIAL_MATCH"
        ),
        notices=notices,
    )


# --------------------------------------------------------------------------------------
# get_conflict_subgraph (REQ-FN-304)
# --------------------------------------------------------------------------------------


def _subgraph_envelope(corpus: _Corpus, seeds: _Seeds, plan: SubgraphPlan, kept: int, all_excerpts: bool) -> Envelope:
    data = plan.data(kept, all_excerpts=all_excerpts)
    summary = data["summary"]
    omitted = summary["omitted_nodes"] + summary["omitted_edges"]
    if seeds.unknown:
        data.update(_unknown_documents(corpus, seeds.unknown))

    notices = [corpus.status_notice, *seeds.notices]
    if not all_excerpts:
        notices.append("Excerpts are given for conflict edges only, so that more of the graph fits the payload limit.")
    if omitted:
        notices.append(
            f"The neighbourhood holds {plan.document_count} documents and {plan.citation_count} "
            f"citations; {summary['omitted_nodes']} documents and {summary['omitted_edges']} citations were left out to "
            f"stay under the payload limit. Kept in this order: {_SUBGRAPH_ORDER}. Use fewer documents or depth 1 for "
            "a complete graph."
        )
    hidden_conflicts = plan.conflict_count - sum(1 for edge in data["edges"] if edge["conflict"])
    if hidden_conflicts:
        notices.append(
            f"{hidden_conflicts} of the citations left out are conflicts. detect_standard_conflicts lists every conflict."
        )
    anchors = [
        *seeds.anchors(),
        *(edge["anchor"] for edge in data["edges"] if edge["conflict"]),
        *(node["id"] for node in data["nodes"]),
    ]
    result = envelope(
        data=data,
        total_available=plan.document_count + plan.citation_count,
        provenance=corpus.provenance(seeds.names, anchors, seeds.status),
        notices=notices,
    )
    return _mark_truncated(result, bool(omitted))


# --------------------------------------------------------------------------------------
# Tool registration
# --------------------------------------------------------------------------------------


def _preload() -> None:
    """Load the graph and both indexes when the server starts (REQ-SW-006).

    A missing or unreadable corpus does not stop the server: the first Suite C call reports it.
    """
    try:
        graph = _corpus().graph
    except (GatewayError, sqlite3.Error):
        logger.warning("Citation graph not loaded at start-up; the first Suite C call will try again.")
        return
    logger.info(
        "Citation graph loaded: %d documents, %d citations, %.1f ms",
        graph.document_count, graph.citation_count, graph.load_ms,
    )


def register(mcp: GovernedMCPServer) -> None:
    """Register the four Suite C tools on the server."""
    _preload()

    @mcp.tool(title="Trace references of an ITU Recommendation")
    async def trace_normative_refs(
        doc_id: DocId,
        depth: Annotated[int, Field(ge=1, le=3, description="How many citation hops to follow, 1 to 3.")] = 1,
    ) -> Envelope:
        """List what an ITU Recommendation cites (outbound) and which documents cite it (inbound).

        Returns the document's own registry record (status, edition in force, edition history) and two
        lists, `outbound` and `inbound`. Each item is one citation: the document reached, its status and
        edition in force, the hop distance, the document it was reached from (`via`), whether the citation
        is Normative or Informative, and the edition cited with the status of that edition. Hops beyond
        the first follow normative citations only; informative (bibliography) citations are listed for
        the document itself. Use it to answer "what does X depend on" and "who depends on X". Corpus
        limit: only the parsed IMT-2020 Recommendations of the v1 corpus (ITU-R M-series, ITU-T
        Y.3100-series) have outbound references; other documents are known only as citation targets.
        """
        corpus = _corpus()
        seeds = _resolve(corpus, [doc_id], "doc_id")
        if not seeds.documents:
            return _not_found(corpus, seeds, {"depth": depth, "outbound": [], "inbound": []})
        root = seeds.documents[0].doc_id
        traced: list[_Traced] = [
            (direction, hop) for direction in _DIRECTIONS for hop in corpus.graph.trace(root, depth, direction)
        ]
        ranked = sorted(traced, key=_trace_priority)
        return _fit(len(ranked), lambda kept: _trace_envelope(corpus, seeds, depth, ranked, kept), corpus.byte_budget)

    @mcp.tool(title="Detect conflicts between ITU standards")
    async def detect_standard_conflicts(
        doc_ids: Annotated[list[DocId], Field(min_length=1, max_length=10, description="1 to 10 document identifiers.")],
    ) -> Envelope:
        """Report citation conflicts for one or more ITU Recommendations, with verbatim evidence.

        Three categories. SUPERSEDED_REFERENCE: a document in force cites a superseded or withdrawn
        edition (critical if the citation is normative, warning if informative); the item gives the cited
        edition, the edition in force, the verbatim reference line, section and page. VERSION_DRIFT: the
        named documents and the documents they cite name different editions of the same target (warning).
        UNRESOLVED_REFERENCE: a normative citation of a document whose currency the gateway cannot verify
        (info). An empty `conflicts` list means none was found in the parsed text. Corpus limit: conflicts
        are known only for the parsed IMT-2020 Recommendations of the v1 corpus.
        """
        corpus = _corpus()
        seeds = _resolve(corpus, doc_ids, "doc_ids")
        if not seeds.documents:
            return _not_found(corpus, seeds, {"conflicts": []})
        scan = _scan_conflicts(corpus.graph, seeds.doc_ids)
        return _fit(len(scan.items), lambda kept: _conflicts_envelope(corpus, seeds, scan, kept), corpus.byte_budget)

    @mcp.tool(title="Compare definitions of a term across ITU Recommendations")
    async def compare_term_definitions(
        term: Annotated[
            str,
            Field(min_length=2, max_length=80, description="Technical term, e.g. 'IMT-2020', 'user plane', 'QoE'."),
        ],
    ) -> Envelope:
        """Return every verbatim definition of a term in the parsed Recommendations and flag divergences.

        Definitions with the same text are grouped into variants. Each variant lists its source clauses
        (document, clause, page, the source the document attributes the definition to) and is classed
        against the most common text as identical, editorial or substantive, with a word-level diff. The
        classification is a deterministic word-similarity measure, not a judgement of meaning. Corpus
        limit: terms defined in clause 3 of the parsed ITU-T Y.3100-series Recommendations; an unknown
        term returns the list of available terms.
        """
        corpus = _corpus()
        query = " ".join(term.split())
        match = corpus.terms.lookup(query)
        if match.term is not None:
            return _term_comparison(corpus, query, match.term, exact=match.kind == "exact")
        if match.candidates:
            return _term_candidates(corpus, query, match.candidates)
        return _term_not_found(corpus, query, match.closest)

    @mcp.tool(title="Get the citation graph around ITU Recommendations")
    async def get_conflict_subgraph(
        doc_ids: Annotated[list[DocId], Field(min_length=1, max_length=10, description="1 to 10 document identifiers.")],
        depth: Annotated[int, Field(ge=1, le=2, description="Citation hops around the documents, 1 or 2.")] = 1,
    ) -> Envelope:
        """Return the citation graph around the named documents as nodes and edges, for display.

        Nodes are documents (sector, kind, status, edition in force, whether the PDF was parsed, number of
        conflicts). Edges are citations in either direction within `depth` hops, with the reference type,
        the cited edition and its status, and a conflict label with severity (SUPERSEDED_REFERENCE,
        VERSION_DRIFT, UNRESOLVED_REFERENCE or none). Use detect_standard_conflicts for the itemized
        evidence. A large neighbourhood is cut to the payload limit, conflicts first; `summary` says how
        many nodes and edges were left out.
        """
        corpus = _corpus()
        seeds = _resolve(corpus, doc_ids, "doc_ids")
        if not seeds.documents:
            return _not_found(corpus, seeds, empty_graph(depth))
        plan = SubgraphPlan(corpus.graph, seeds.doc_ids, depth)
        detailed = _subgraph_envelope(corpus, seeds, plan, plan.step_count, all_excerpts=True)
        if _fits(detailed, corpus.byte_budget):
            return detailed
        return _fit(
            plan.step_count,
            lambda kept: _subgraph_envelope(corpus, seeds, plan, kept, all_excerpts=False),
            corpus.byte_budget,
        )
