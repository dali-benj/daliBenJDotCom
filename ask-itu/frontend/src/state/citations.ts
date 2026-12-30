/**
 * Resolves inline [[anchor]] citations against the tool results of the current turn
 * (REQ-FN-403, REQ-UI-002 pane synchronisation).
 */

import type { Envelope, GraphData, JsonValue } from "../api/types";
import { safeExternalUrl } from "../api/urls";
import type { TurnState } from "./reducer";

export type CitationStatus = "anchored" | "unanchored" | "removed";

export interface ResolvedCitation {
  anchor: string;
  status: CitationStatus;
  /** Tool call whose provenance carries the anchor, when there is one. */
  callId: string | null;
  tool: string | null;
  sourceUrl: string | null;
}

export type GraphTarget = { kind: "node"; id: string } | { kind: "edge"; id: string };

/**
 * The validator's verdict wins: an anchor it lists as unanchored or removed is shown as a warning
 * even if a tool result happens to carry the same string.
 */
export function resolveCitation(turn: TurnState, anchor: string): ResolvedCitation {
  const base = { anchor, callId: null, tool: null, sourceUrl: null };
  if (turn.citations?.removed.includes(anchor)) {
    return { ...base, status: "removed" };
  }
  if (turn.citations?.unanchored.includes(anchor)) {
    return { ...base, status: "unanchored" };
  }
  const validated = turn.citations?.anchors.find((entry) => entry.anchor === anchor);
  if (validated) {
    return {
      anchor,
      status: "anchored",
      callId: validated.call_id,
      tool: validated.tool,
      sourceUrl: safeExternalUrl(validated.source_url),
    };
  }
  const call = turn.toolCalls.find((candidate) =>
    candidate.result?.envelope.provenance?.exact_anchors?.includes(anchor),
  );
  if (call) {
    return { anchor, status: "anchored", callId: call.callId, tool: call.tool, sourceUrl: safeExternalUrl(anchor) };
  }
  return { ...base, status: "unanchored" };
}

/**
 * Maps an anchor to a graph element: an edge anchor ("ITU-T Y.3102 -> ITU-T Y.3150 (2018)"),
 * a document id ("ITU-T Y.3100") or a clause of a document ("ITU-T Y.3100 §3.2.6").
 */
export function graphTargetForAnchor(anchor: string, graph: GraphData | null): GraphTarget | null {
  if (graph === null) {
    return null;
  }
  const edge = graph.edges.find((candidate) => candidate.anchor === anchor);
  if (edge) {
    return { kind: "edge", id: edge.id };
  }
  let best: string | null = null;
  for (const node of graph.nodes) {
    const matches = anchor === node.id || anchor.startsWith(`${node.id} `);
    if (matches && (best === null || node.id.length > best.length)) {
      best = node.id;
    }
  }
  return best === null ? null : { kind: "node", id: best };
}

const MAX_SEARCH_DEPTH = 8;

/** Fields that identify a citable record inside tool data, and fields that hold its official page. */
const RECORD_KEYS: readonly string[] = ["anchor", "code", "indicator_code", "doc_id", "id"];
const URL_KEYS: readonly string[] = ["source_url", "cited_edition_url"];

function collectRecordUrls(node: JsonValue | undefined, found: Map<string, string>, depth: number): void {
  if (node === null || typeof node !== "object" || depth > MAX_SEARCH_DEPTH) {
    return;
  }
  if (Array.isArray(node)) {
    for (const item of node) {
      collectRecordUrls(item, found, depth + 1);
    }
    return;
  }
  let url: string | null = null;
  for (const key of URL_KEYS) {
    const value = node[key];
    url = typeof value === "string" ? safeExternalUrl(value) : null;
    if (url !== null) {
      break;
    }
  }
  if (url !== null) {
    for (const key of RECORD_KEYS) {
      const id = node[key];
      if (typeof id === "string" && !found.has(id)) {
        found.set(id, url);
      }
    }
  }
  for (const value of Object.values(node)) {
    collectRecordUrls(value, found, depth + 1);
  }
}

/**
 * `record identifier -> official page` for every record in a tool result that carries a link.
 * The gateway's records name themselves in different fields: observations and clauses use "anchor",
 * indicators "code", standards "doc_id", graph nodes "id". The first record found wins.
 */
export function recordSourceUrls(data: JsonValue | undefined): Map<string, string> {
  const found = new Map<string, string>();
  collectRecordUrls(data, found, 0);
  return found;
}

/**
 * Finds the official source link of the record that `anchor` names in a tool result.
 * An observation anchor such as "IT_NET_USER:KEN:2024" has no page of its own: it links to its indicator.
 */
export function sourceUrlForAnchor(data: JsonValue | undefined, anchor: string, known?: ReadonlyMap<string, string>): string | null {
  const urls = known ?? recordSourceUrls(data);
  const direct = urls.get(anchor);
  if (direct) {
    return direct;
  }
  const colon = anchor.indexOf(":");
  return colon > 0 ? (urls.get(anchor.slice(0, colon)) ?? null) : null;
}

/**
 * The official page behind each anchor of one tool result, by the same rules the gateway uses for
 * the `citations` event: a URL anchor is its own link, then the record the anchor names, then its
 * indicator, then the one source document when the result names exactly one.
 */
export function anchorSourceUrls(envelope: Pick<Envelope, "data" | "provenance"> | null | undefined): Map<string, string> {
  const links = new Map<string, string>();
  const anchors = envelope?.provenance?.exact_anchors ?? [];
  const records = recordSourceUrls(envelope?.data ?? undefined);
  const documents = anchors.filter((anchor) => anchor.startsWith("https://"));
  const onlyDocument = documents.length === 1 ? safeExternalUrl(documents[0]) : null;
  for (const anchor of anchors) {
    const url = safeExternalUrl(anchor) ?? sourceUrlForAnchor(undefined, anchor, records) ?? onlyDocument;
    if (url !== null) {
      links.set(anchor, url);
    }
  }
  return links;
}

/** `anchor -> official page` as the gateway reported it in the `citations` event of the turn. */
export function citedSourceUrls(turn: Pick<TurnState, "citations">): Map<string, string> {
  const links = new Map<string, string>();
  for (const entry of turn.citations?.anchors ?? []) {
    const url = safeExternalUrl(entry.source_url);
    if (url !== null) {
      links.set(entry.anchor, url);
    }
  }
  return links;
}
