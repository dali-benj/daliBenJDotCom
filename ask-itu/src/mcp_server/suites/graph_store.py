"""Read-only repository over the standards citation graph (REQ-SW-006, SAD VC-03.1, ADR-002).

`standards_nodes`, `standards_editions` and `citation_edges` are read once from corpus.db into a
`networkx.MultiDiGraph`. A multigraph is required: one document can cite another several times with
different editions or reference types (ITU-R M.2012 cites M.2150-2 and M.2150-3), and each citation
is a separate, citable record.

The rest of Suite C sees only `CitationGraph` and the three record types below, never networkx or
SQL. That is the repository boundary ADR-002 asks for: a different graph store needs a new
`CitationGraph` and nothing else.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Literal

import networkx as nx

from ..runtime import Runtime

Direction = Literal["outbound", "inbound"]

_CACHE_KEY = "conflict_mapper.citation_graph"
_ITU_SECTORS = ("ITU-T", "ITU-R", "ITU-D")


@dataclass(frozen=True, slots=True)
class Document:
    """One row of `standards_nodes`: a Recommendation, a Report or an external publication."""

    doc_id: str
    sector: str
    kind: str
    title: str
    status: str
    edition_date: str | None
    in_force_edition: str | None
    superseded_by: str | None
    source_url: str | None
    ingested: bool

    @property
    def label(self) -> str:
        """Identifier without the sector: "Y.3100", "Report M.2410". External ids are kept whole."""
        if self.kind != "external" and self.sector in _ITU_SECTORS:
            return self.doc_id.removeprefix(f"{self.sector} ")
        return self.doc_id


@dataclass(frozen=True, slots=True)
class Edition:
    """One row of `standards_editions`."""

    label: str
    date: str | None
    status: str
    source_url: str | None


@dataclass(frozen=True, slots=True)
class Citation:
    """One row of `citation_edges`: `source` cites `target`, optionally a dated edition of it."""

    id: int
    source: str
    target: str
    ref_type: str
    cited_edition: str | None
    cited_edition_status: str | None
    cited_edition_date: str | None
    source_section: str | None
    source_page: str | None
    excerpt: str | None

    @property
    def normative(self) -> bool:
        return self.ref_type == "Normative"

    @property
    def anchor(self) -> str:
        """Citable form: "ITU-T Y.3102 -> ITU-T Y.3150 (2018)"; undated citations have no parenthesis."""
        edition = f" ({self.cited_edition})" if self.cited_edition else ""
        return f"{self.source} -> {self.target}{edition}"


@dataclass(frozen=True, slots=True)
class Hop:
    """One citation crossed by a breadth-first trace, `hop` steps away from the root document."""

    hop: int
    via: str
    citation: Citation
    document: Document


def citation_order(citation: Citation) -> tuple[bool, str, str, int]:
    """Sort key: normative citations first, then by source, target and row id."""
    return (not citation.normative, citation.source, citation.target, citation.id)


class CitationGraph:
    """The citation graph and edition history of the corpus, held in memory for the process lifetime."""

    def __init__(
        self,
        documents: Iterable[Document],
        editions: dict[str, tuple[Edition, ...]],
        citations: Iterable[Citation],
        load_ms: float = 0.0,
    ) -> None:
        self._graph = nx.MultiDiGraph()
        for document in documents:
            self._graph.add_node(document.doc_id, document=document)
        for citation in citations:
            self._graph.add_edge(citation.source, citation.target, key=citation.id, citation=citation)
        self._undirected = self._graph.to_undirected(as_view=True)
        self._editions = editions
        self.load_ms = load_ms

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> CitationGraph:
        """Read the three standards tables. Called once per process (see `citation_graph`)."""
        started = time.perf_counter()
        documents = [
            Document(
                doc_id=row["doc_id"],
                sector=row["sector"],
                kind=row["node_kind"],
                title=row["title"],
                status=row["status"],
                edition_date=row["edition_date"],
                in_force_edition=row["in_force_edition"],
                superseded_by=row["superseded_by"],
                source_url=row["source_url"],
                ingested=bool(row["ingested"]),
            )
            for row in conn.execute(
                "SELECT doc_id, sector, node_kind, title, status, edition_date, in_force_edition,"
                " superseded_by, source_url, ingested FROM standards_nodes"
            )
        ]
        by_document: dict[str, list[Edition]] = {}
        for row in conn.execute(
            "SELECT doc_id, edition_label, edition_date, status, source_url FROM standards_editions"
            " ORDER BY doc_id, edition_date, edition_label"
        ):
            by_document.setdefault(row["doc_id"], []).append(
                Edition(row["edition_label"], row["edition_date"], row["status"], row["source_url"])
            )
        citations = [
            Citation(
                id=row["id"],
                source=row["source_doc_id"],
                target=row["target_doc_id"],
                ref_type=row["ref_type"],
                cited_edition=row["cited_edition"],
                cited_edition_status=row["cited_edition_status"],
                cited_edition_date=row["cited_edition_date"],
                source_section=row["source_section"],
                source_page=row["source_page"],
                excerpt=row["excerpt"],
            )
            for row in conn.execute(
                "SELECT id, source_doc_id, target_doc_id, ref_type, cited_edition, cited_edition_status,"
                " cited_edition_date, source_section, source_page, excerpt FROM citation_edges"
            )
        ]
        editions = {doc_id: tuple(rows) for doc_id, rows in by_document.items()}
        return cls(documents, editions, citations, load_ms=(time.perf_counter() - started) * 1000)

    # ---- documents and editions --------------------------------------------------------

    def require(self, doc_id: str) -> Document:
        """Document with a registry identifier, e.g. the end of a citation (a foreign key in corpus.db)."""
        return self._graph.nodes[doc_id]["document"]

    def documents(self) -> list[Document]:
        return sorted((data["document"] for _, data in self._graph.nodes(data=True)), key=lambda d: d.doc_id)

    def editions(self, doc_id: str) -> tuple[Edition, ...]:
        """Published editions, oldest first. Empty for external documents."""
        return self._editions.get(doc_id, ())

    def edition(self, doc_id: str, label: str | None) -> Edition | None:
        return next((e for e in self.editions(doc_id) if e.label == label), None)

    # ---- citations ---------------------------------------------------------------------

    def outbound(self, doc_id: str) -> list[Citation]:
        """Citations made by `doc_id`, normative first."""
        edges = self._graph.out_edges(doc_id, data="citation")
        return sorted((citation for _, _, citation in edges), key=citation_order)

    def inbound(self, doc_id: str) -> list[Citation]:
        """Citations of `doc_id` by other documents, normative first."""
        edges = self._graph.in_edges(doc_id, data="citation")
        return sorted((citation for _, _, citation in edges), key=citation_order)

    def citations_among(self, doc_ids: Collection[str]) -> list[Citation]:
        """Every citation whose source and target are both in `doc_ids`."""
        edges = self._graph.subgraph(doc_ids).edges(data="citation")
        return sorted((citation for _, _, citation in edges), key=citation_order)

    # ---- traversal ---------------------------------------------------------------------

    def neighbourhood(self, seeds: Iterable[str], depth: int) -> dict[str, int]:
        """Documents within `depth` citations of any seed, in either direction, with their distance."""
        distance: dict[str, int] = {}
        for seed in seeds:
            reached = nx.single_source_shortest_path_length(self._undirected, seed, cutoff=depth)
            for doc_id, hops in reached.items():
                distance[doc_id] = min(hops, distance.get(doc_id, hops))
        return distance

    def trace(self, root: str, depth: int, direction: Direction) -> list[Hop]:
        """Breadth-first trace of the normative citation chain from `root`, forwards or backwards.

        Only normative citations are followed: a document depends on what it cites normatively, not
        on its bibliography. The informative citations of `root` itself are listed at hop 1 and are
        not followed. Each document is expanded once, at its shortest distance, so citation cycles
        end the walk instead of repeating it. A hop lists every normative citation that links a
        document at distance `hop - 1` to one at distance `hop`; citations that lead back to a nearer
        document are skipped.
        """
        distance = {root: 0}
        frontier = [root]
        hops: list[Hop] = []
        for hop in range(1, depth + 1):
            reached: dict[str, None] = {}  # insertion-ordered set
            for via in frontier:
                for citation in self.outbound(via) if direction == "outbound" else self.inbound(via):
                    other = citation.target if direction == "outbound" else citation.source
                    if citation.normative and distance.setdefault(other, hop) == hop:
                        reached[other] = None
                        hops.append(Hop(hop, via, citation, self.require(other)))
                    elif not citation.normative and hop == 1 and other != root:
                        hops.append(Hop(hop, via, citation, self.require(other)))
            frontier = list(reached)
        return hops

    # ---- facts for reports -------------------------------------------------------------

    @property
    def document_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def citation_count(self) -> int:
        return self._graph.number_of_edges()


def citation_graph(runtime: Runtime) -> CitationGraph:
    """The graph of this process, loaded on first use and kept in `runtime.cache`."""
    graph = runtime.cache.get(_CACHE_KEY)
    if graph is None:
        graph = CitationGraph.load(runtime.corpus)
        runtime.cache[_CACHE_KEY] = graph
    return graph
