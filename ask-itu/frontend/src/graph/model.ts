/**
 * Pure helpers for the reference check (REQ-UI-002 item 3, REQ-US-004): the citations between
 * standards that `get_conflict_subgraph` returns, grouped by the document that makes them and put
 * into words. The view in components/ReferenceCheck.tsx only lays these out.
 */

import type { ConflictKind, GraphData, GraphEdge, GraphNode, NodeStatus, Severity } from "../api/types";

export type NodeTone = "inforce" | "superseded" | "external" | "unknown";

const NODE_TONES: Readonly<Record<NodeStatus, NodeTone>> = {
  "In Force": "inforce",
  Superseded: "superseded",
  Withdrawn: "superseded",
  External: "external",
  Unknown: "unknown",
};

/** Statuses outside the contract are shown as Unknown instead of breaking the view. */
export function nodeTone(status: string): NodeTone {
  return NODE_TONES[status as NodeStatus] ?? "unknown";
}

/** What the check found for one citation. */
export type Verdict = "replaced" | "inconsistent" | "unmatched" | "current";

const VERDICTS: Readonly<Record<ConflictKind, Verdict>> = {
  SUPERSEDED_REFERENCE: "replaced",
  VERSION_DRIFT: "inconsistent",
  UNRESOLVED_REFERENCE: "unmatched",
};

export function verdictOf(edge: Pick<GraphEdge, "conflict">): Verdict {
  return edge.conflict ? (VERDICTS[edge.conflict] ?? "unmatched") : "current";
}

const SEVERITY_RANK: Readonly<Record<Severity, number>> = { critical: 0, warning: 1, info: 2, none: 3 };

/** Most severe first, then by the cited document. */
export function orderEdges(edges: readonly GraphEdge[]): GraphEdge[] {
  return [...edges].sort(
    (a, b) =>
      (SEVERITY_RANK[a.severity] ?? 3) - (SEVERITY_RANK[b.severity] ?? 3) ||
      a.source.localeCompare(b.source, "en") ||
      a.target.localeCompare(b.target, "en"),
  );
}

export function conflictEdges(graph: GraphData): GraphEdge[] {
  return orderEdges(graph.edges.filter((edge) => edge.conflict !== null));
}

export interface Tally {
  replaced: number;
  inconsistent: number;
  unmatched: number;
  current: number;
  total: number;
}

/** How many citations of the graph got each verdict. */
export function tally(graph: GraphData): Tally {
  const counts: Tally = { replaced: 0, inconsistent: 0, unmatched: 0, current: 0, total: graph.edges.length };
  for (const edge of graph.edges) {
    counts[verdictOf(edge)] += 1;
  }
  return counts;
}

export interface DocumentGroup {
  /** Identifier of the citing document, for example "ITU-T Y.3102". */
  id: string;
  /** Its record, or null when the payload limit dropped the node and kept its citations. */
  node: GraphNode | null;
  /** Citations with a finding, most severe first. */
  findings: GraphEdge[];
  /** Citations without a finding. */
  current: GraphEdge[];
}

/**
 * The citations grouped by the document that makes them: documents with the most findings first,
 * then by identifier. A document that is only cited, and cites nothing here, gets no group.
 */
export function groupBySource(graph: GraphData): DocumentGroup[] {
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
  const groups = new Map<string, DocumentGroup>();
  for (const edge of orderEdges(graph.edges)) {
    let group = groups.get(edge.source);
    if (!group) {
      group = { id: edge.source, node: nodes.get(edge.source) ?? null, findings: [], current: [] };
      groups.set(edge.source, group);
    }
    (edge.conflict === null ? group.current : group.findings).push(edge);
  }
  return [...groups.values()].sort((a, b) => b.findings.length - a.findings.length || a.id.localeCompare(b.id, "en"));
}

function plural(count: number, singular: string, pluralForm: string = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}

/** "17 citations between 17 documents", plus what the payload limit left out. */
export function scopeSentence(graph: GraphData): string {
  const { summary } = graph;
  const checked = `This check covers ${plural(summary.edges, "citation")} between ${plural(summary.nodes, "document")}.`;
  if (summary.omitted_nodes === 0 && summary.omitted_edges === 0) {
    return checked;
  }
  return `${checked} ${plural(summary.omitted_nodes, "more document")} and ${plural(summary.omitted_edges, "citation")} were left out to keep the result small.`;
}

/** One sentence that says what is wrong with a citation, or that nothing is. */
export function verdictSentence(edge: GraphEdge, target: Pick<GraphNode, "edition" | "status"> | null): string {
  switch (verdictOf(edge)) {
    case "replaced":
      return target?.edition
        ? `This edition has been replaced. The edition in force is ${target.edition}.`
        : "This edition has been replaced by a newer one.";
    case "inconsistent":
      return edge.cited_edition_status === "In Force"
        ? "This edition is in force, but other documents in this set cite a different edition."
        : "The cited edition does not match the editions that other documents cite or that ITU lists.";
    case "unmatched":
      return "The cited document or edition could not be matched to a published record.";
    case "current":
      return edge.cited_edition ? "The cited edition is in force." : "Cited without a date, which means the edition in force.";
  }
}

/** "ITU-T Y.3150, edition 2018", or the identifier alone for an undated citation. */
export function citedText(edge: Pick<GraphEdge, "target" | "cited_edition">): string {
  return edge.cited_edition ? `${edge.target}, edition ${edge.cited_edition}` : edge.target;
}

export const REFERENCE_TYPES: Readonly<Record<GraphEdge["ref_type"], string>> = {
  Normative: "Normative: the citing document requires it",
  Informative: "Informative: cited as background",
};
