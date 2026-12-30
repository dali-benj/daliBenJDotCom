import { describe, expect, it } from "vitest";

import { HERO_SEEDS, mockGraph } from "../../mock/illustrative-fixtures";
import type { GraphData, GraphEdge, GraphNode } from "../api/types";
import { citedText, conflictEdges, groupBySource, nodeTone, scopeSentence, tally, verdictOf, verdictSentence } from "./model";

function edge(overrides: Partial<GraphEdge>): GraphEdge {
  return {
    id: "e",
    source: "ITU-T A.1",
    target: "ITU-T B.1",
    ref_type: "Normative",
    cited_edition: null,
    cited_edition_status: null,
    conflict: null,
    severity: "none",
    source_section: null,
    source_page: null,
    excerpt: null,
    anchor: "ITU-T A.1 -> ITU-T B.1",
    ...overrides,
  };
}

function node(id: string, overrides: Partial<GraphNode> = {}): GraphNode {
  return {
    id,
    label: id,
    sector: "ITU-T",
    kind: "recommendation",
    title: `Title of ${id}`,
    status: "In Force",
    edition: "2020",
    ingested: true,
    is_seed: false,
    source_url: null,
    conflict_count: 0,
    ...overrides,
  };
}

function graphOf(nodes: GraphNode[], edges: GraphEdge[], omitted: { nodes: number; edges: number } = { nodes: 0, edges: 0 }): GraphData {
  return {
    ...mockGraph(HERO_SEEDS),
    nodes,
    edges,
    summary: {
      nodes: nodes.length,
      edges: edges.length,
      superseded_references: edges.filter((item) => item.conflict === "SUPERSEDED_REFERENCE").length,
      version_drifts: edges.filter((item) => item.conflict === "VERSION_DRIFT").length,
      unresolved_references: edges.filter((item) => item.conflict === "UNRESOLVED_REFERENCE").length,
      omitted_nodes: omitted.nodes,
      omitted_edges: omitted.edges,
    },
  };
}

describe("verdict of one citation", () => {
  it("maps each finding code to a verdict, and no finding to current", () => {
    expect(verdictOf(edge({ conflict: "SUPERSEDED_REFERENCE" }))).toBe("replaced");
    expect(verdictOf(edge({ conflict: "VERSION_DRIFT" }))).toBe("inconsistent");
    expect(verdictOf(edge({ conflict: "UNRESOLVED_REFERENCE" }))).toBe("unmatched");
    expect(verdictOf(edge({}))).toBe("current");
    // A finding code added to the contract later is shown as not matched, not as up to date.
    expect(verdictOf({ conflict: "SOMETHING_NEW" as GraphEdge["conflict"] })).toBe("unmatched");
  });

  it("says in one sentence what is wrong, naming the edition in force when it is known", () => {
    const replaced = edge({ conflict: "SUPERSEDED_REFERENCE", cited_edition: "2018" });
    expect(verdictSentence(replaced, { edition: "2020", status: "In Force" })).toBe(
      "This edition has been replaced. The edition in force is 2020.",
    );
    expect(verdictSentence(replaced, null)).toBe("This edition has been replaced by a newer one.");
    expect(verdictSentence(edge({ conflict: "VERSION_DRIFT", cited_edition_status: "In Force" }), null)).toContain(
      "other documents in this set cite a different edition",
    );
    expect(verdictSentence(edge({ conflict: "UNRESOLVED_REFERENCE" }), null)).toContain("could not be matched");
    expect(verdictSentence(edge({ cited_edition: "2020" }), null)).toBe("The cited edition is in force.");
    expect(verdictSentence(edge({}), null)).toBe("Cited without a date, which means the edition in force.");
  });

  it("names the cited document with its edition when one is cited", () => {
    expect(citedText({ target: "ITU-T Y.3150", cited_edition: "2018" })).toBe("ITU-T Y.3150, edition 2018");
    expect(citedText({ target: "ITU-T Y.3150", cited_edition: null })).toBe("ITU-T Y.3150");
  });
});

describe("the whole check", () => {
  const edges = [
    edge({ id: "1", source: "ITU-T B.9", target: "ITU-T C.1" }),
    edge({ id: "2", source: "ITU-T A.1", target: "ITU-T C.2", conflict: "VERSION_DRIFT", severity: "warning" }),
    edge({ id: "3", source: "ITU-T A.1", target: "ITU-T C.1", conflict: "SUPERSEDED_REFERENCE", severity: "critical" }),
    edge({ id: "4", source: "ITU-T A.1", target: "ITU-T C.3" }),
    edge({ id: "5", source: "ITU-T Z.1", target: "ITU-T C.4", conflict: "UNRESOLVED_REFERENCE", severity: "info" }),
  ];
  const graph = graphOf([node("ITU-T A.1"), node("ITU-T B.9"), node("ITU-T C.1")], edges);

  it("counts every citation exactly once", () => {
    expect(tally(graph)).toEqual({ replaced: 1, inconsistent: 1, unmatched: 1, current: 2, total: 5 });
    const counts = tally(mockGraph(HERO_SEEDS));
    expect(counts.replaced + counts.inconsistent + counts.unmatched + counts.current).toBe(counts.total);
  });

  it("groups citations under the document that makes them, most findings first", () => {
    const groups = groupBySource(graph);
    expect(groups.map((group) => group.id)).toEqual(["ITU-T A.1", "ITU-T Z.1", "ITU-T B.9"]);
    expect(groups[0]?.findings.map((item) => item.id)).toEqual(["3", "2"]); // most severe first
    expect(groups[0]?.current.map((item) => item.id)).toEqual(["4"]);
    expect(groups[0]?.node?.title).toBe("Title of ITU-T A.1");
    // The payload limit can drop a document and keep its citations: the group is still shown.
    expect(groups[1]?.node).toBeNull();
    expect(groups.flatMap((group) => [...group.findings, ...group.current])).toHaveLength(edges.length);
  });

  it("lists the findings most severe first", () => {
    expect(conflictEdges(graph).map((item) => item.id)).toEqual(["3", "2", "5"]);
  });

  it("states the scope, and what the payload limit left out", () => {
    expect(scopeSentence(graph)).toBe("This check covers 5 citations between 3 documents.");
    expect(scopeSentence(graphOf([node("ITU-T A.1")], [edge({})], { nodes: 2, edges: 1 }))).toBe(
      "This check covers 1 citation between 1 document. 2 more documents and 1 citation were left out to keep the result small.",
    );
  });

  it("treats a status outside the contract as unknown", () => {
    expect(nodeTone("In Force")).toBe("inforce");
    expect(nodeTone("Withdrawn")).toBe("superseded");
    expect(nodeTone("External")).toBe("external");
    expect(nodeTone("Pre-published")).toBe("unknown");
  });
});
