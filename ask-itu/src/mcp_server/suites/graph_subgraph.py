"""Graph JSON for the Interactive Conflict Graph Pane (REQ-FN-304).

The frontend consumes `data` of `get_conflict_subgraph` unchanged, so the result has to fit the
payload limit on its own: the generic truncation of the governance layer cuts one list and would
leave edges without their end nodes. `SubgraphPlan` therefore orders the neighbourhood into steps,
most important first:

1. the seed documents (always kept);
2. conflict edges, most severe and nearest to the seeds first;
3. the remaining documents whose PDF was parsed, nearest to the seeds first;
4. normative edges, nearest to the seeds first;
5. informative edges, in the same order.

A step holds the edge or document it is about and, when that is not yet joined to the graph, the
shortest chain of citations that joins it. Any prefix of the steps is therefore a consistent graph
(no edge without both end nodes) in which every document is linked to a seed. The caller picks the
longest prefix that fits and reports what was left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph_conflicts import SEVERITY_RANK, Category, analyse
from .graph_store import Citation, CitationGraph, Document
from .graph_views import shorten

NODE_TITLE_CHARS = 80
EDGE_EXCERPT_CHARS = 160

_SUMMARY_KEYS: dict[Category, str] = {
    "SUPERSEDED_REFERENCE": "superseded_references",
    "VERSION_DRIFT": "version_drifts",
    "UNRESOLVED_REFERENCE": "unresolved_references",
}


@dataclass(frozen=True, slots=True)
class _Step:
    """One unit of the plan: citations to add, and those of their end nodes that are not yet in the graph."""

    nodes: tuple[str, ...]
    citations: tuple[Citation, ...]


class SubgraphPlan:
    """The neighbourhood of the seed documents, ordered so that it can be cut to any size."""

    def __init__(self, graph: CitationGraph, seeds: list[str], depth: int) -> None:
        self._graph = graph
        self.seeds = seeds
        self.depth = depth
        self._distance = graph.neighbourhood(seeds, depth)
        self._citations = sorted(graph.citations_among(self._distance), key=self._proximity_order)
        self._labels = analyse(graph, self._citations).edge_labels()
        self._steps = self._plan()

    @property
    def step_count(self) -> int:
        return len(self._steps)

    @property
    def document_count(self) -> int:
        """Documents of the whole neighbourhood, before anything is left out."""
        return len(self._distance)

    @property
    def citation_count(self) -> int:
        """Citations of the whole neighbourhood, before anything is left out."""
        return len(self._citations)

    @property
    def conflict_count(self) -> int:
        """Conflict edges of the whole neighbourhood, before anything is left out."""
        return len(self._labels)

    def _plan(self) -> list[_Step]:
        included = set(self.seeds)
        used: set[int] = set()
        steps: list[_Step] = []

        def link(doc_id: str) -> list[Citation]:
            """Citations that join `doc_id` to the graph so far, found by walking towards the seeds."""
            chain: list[Citation] = []
            while doc_id not in included:
                step = next(c for c in self._citations if self._leads_nearer(c, doc_id))
                chain.append(step)
                doc_id = step.target if step.source == doc_id else step.source
            return chain[::-1]

        def add(chain: list[Citation]) -> None:
            ends = dict.fromkeys(doc_id for citation in chain for doc_id in (citation.source, citation.target))
            missing = tuple(doc_id for doc_id in ends if doc_id not in included)
            included.update(missing)
            used.update(citation.id for citation in chain)
            steps.append(_Step(missing, tuple(chain)))

        def add_citation(citation: Citation) -> None:
            if citation.id in used:
                return
            joined = citation.source in included or citation.target in included
            nearer = min(citation.source, citation.target, key=lambda d: (self._distance[d], d))
            add([*([] if joined else link(nearer)), citation])

        conflicts = [c for c in self._citations if c.id in self._labels]
        for citation in sorted(conflicts, key=self._conflict_order):
            add_citation(citation)
        parsed = (d for d in self._distance if self._graph.require(d).ingested)
        for doc_id in sorted(parsed, key=lambda d: (self._distance[d], d)):
            if doc_id not in included:
                add(link(doc_id))
        for citation in self._citations:
            add_citation(citation)
        return steps

    def _leads_nearer(self, citation: Citation, doc_id: str) -> bool:
        """True when `citation` joins `doc_id` to a document one hop nearer to the seeds."""
        other = citation.target if citation.source == doc_id else citation.source
        return doc_id in (citation.source, citation.target) and self._distance[other] == self._distance[doc_id] - 1

    def _hops(self, citation: Citation) -> int:
        return self._distance[citation.source] + self._distance[citation.target]

    def _conflict_order(self, citation: Citation) -> tuple[int, int, str, str, int]:
        """Most severe first, then by the distance of both ends from the seeds."""
        severity = self._labels[citation.id][1]
        return (SEVERITY_RANK[severity], self._hops(citation), citation.source, citation.target, citation.id)

    def _proximity_order(self, citation: Citation) -> tuple[bool, int, str, str, int]:
        """Normative before informative, then by the distance of both ends from the seeds."""
        return (not citation.normative, self._hops(citation), citation.source, citation.target, citation.id)

    def data(self, steps: int, *, all_excerpts: bool) -> dict[str, Any]:
        """Graph JSON built from the seeds and the first `steps` steps of the plan.

        Conflict edges come first in `edges`, most severe first, and always carry their excerpt; the
        other edges carry it only when `all_excerpts` is set.
        """
        kept = self._steps[:steps]
        node_ids = [*self.seeds, *(doc_id for step in kept for doc_id in step.nodes)]
        citations = [citation for step in kept for citation in step.citations]
        citations.sort(key=lambda c: SEVERITY_RANK[self._labels.get(c.id, (None, "none"))[1]])  # stable: plan order kept

        summary = dict.fromkeys(_SUMMARY_KEYS.values(), 0)
        conflicts_at: dict[str, int] = {}
        for citation in citations:
            label = self._labels.get(citation.id)
            if label:
                summary[_SUMMARY_KEYS[label[0]]] += 1
                for doc_id in {citation.source, citation.target}:
                    conflicts_at[doc_id] = conflicts_at.get(doc_id, 0) + 1

        return {
            "nodes": [self._node(self._graph.require(d), conflicts_at.get(d, 0)) for d in node_ids],
            "edges": [self._edge(c, all_excerpts) for c in citations],
            "seed_doc_ids": list(self.seeds),
            "depth": self.depth,
            "summary": {
                "nodes": len(node_ids),
                "edges": len(citations),
                **summary,
                "omitted_nodes": len(self._distance) - len(node_ids),
                "omitted_edges": len(self._citations) - len(citations),
            },
        }

    def _node(self, document: Document, conflict_count: int) -> dict[str, Any]:
        return {
            "id": document.doc_id,
            "label": document.label,
            "sector": document.sector,
            "kind": document.kind,
            "title": shorten(document.title, NODE_TITLE_CHARS),
            "status": document.status,
            "edition": document.in_force_edition,
            "ingested": document.ingested,
            "is_seed": document.doc_id in self.seeds,
            "source_url": document.source_url,
            "conflict_count": conflict_count,
        }

    def _edge(self, citation: Citation, all_excerpts: bool) -> dict[str, Any]:
        conflict, severity = self._labels.get(citation.id, (None, "none"))
        show_excerpt = citation.excerpt is not None and (all_excerpts or conflict is not None)
        return {
            "id": f"e{citation.id}",
            "source": citation.source,
            "target": citation.target,
            "ref_type": citation.ref_type,
            "cited_edition": citation.cited_edition,
            "cited_edition_status": citation.cited_edition_status,
            "conflict": conflict,
            "severity": severity,
            "source_section": citation.source_section,
            "source_page": citation.source_page,
            "excerpt": shorten(citation.excerpt, EDGE_EXCERPT_CHARS) if show_excerpt else None,
            "anchor": citation.anchor,
        }


def empty_graph(depth: int) -> dict[str, Any]:
    """Graph JSON with no nodes, returned when no seed document is in the registry."""
    return {
        "nodes": [],
        "edges": [],
        "seed_doc_ids": [],
        "depth": depth,
        "summary": {
            "nodes": 0,
            "edges": 0,
            **dict.fromkeys(_SUMMARY_KEYS.values(), 0),
            "omitted_nodes": 0,
            "omitted_edges": 0,
        },
    }

