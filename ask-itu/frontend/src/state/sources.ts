/**
 * The list of sources under an answer (REQ-FN-403, REQ-UI-002 item 1).
 * An inline `[[anchor]]` is shown as a number; this module gives each cited anchor its number, in
 * the order of first appearance, and a name that a reader outside the field can understand.
 */

import type { JsonValue } from "../api/types";
import { safeExternalUrl } from "../api/urls";
import { anchorSourceUrls, resolveCitation } from "./citations";
import { plainSourceName } from "./labels";
import type { TurnState } from "./reducer";

const CITATION_RE = /\[\[([^[\]\n]{1,300})\]\]/g;

/** Every anchor written in the answer, once each, in the order of first appearance. */
export function citedAnchors(answer: string): string[] {
  const seen = new Set<string>();
  for (const match of answer.matchAll(CITATION_RE)) {
    const anchor = (match[1] ?? "").trim();
    if (anchor) {
      seen.add(anchor);
    }
  }
  return [...seen];
}

/** "3400" -> "3 400": the Radio Regulations group thousands with a space. */
function spaced(value: string): string {
  const [whole = "", fraction] = value.split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, "\u00A0");
  return fraction ? `${grouped}.${fraction}` : grouped;
}

/** URL anchors are long; show the host and the last path segment. */
export function shortUrl(anchor: string): string {
  try {
    const url = new URL(anchor);
    const tail = url.pathname.split("/").filter(Boolean).pop();
    return tail ? `${url.hostname}/\u2026/${tail}` : url.hostname;
  } catch {
    return anchor;
  }
}

const MAX_DEPTH = 8;

const INDICATOR_KEYS = ["code", "indicator_code"] as const;
const INDICATOR_NAMES = ["name", "indicator_name"] as const;
const COUNTRY_KEYS = ["iso3"] as const;
const COUNTRY_NAMES = ["name", "country", "country_name"] as const;

/** The name of the first record in tool data that has `id` in one of `keys`, read from one of `names`. */
function nameOf(data: JsonValue | undefined, keys: readonly string[], names: readonly string[], id: string, depth = 0): string | null {
  if (data === null || typeof data !== "object" || depth > MAX_DEPTH) {
    return null;
  }
  if (Array.isArray(data)) {
    for (const item of data) {
      const found = nameOf(item, keys, names, id, depth + 1);
      if (found) {
        return found;
      }
    }
    return null;
  }
  if (keys.some((key) => data[key] === id)) {
    for (const field of names) {
      const name = data[field];
      if (typeof name === "string" && name.trim()) {
        return name;
      }
    }
  }
  for (const value of Object.values(data)) {
    const found = nameOf(value, keys, names, id, depth + 1);
    if (found) {
      return found;
    }
  }
  return null;
}

const RR_FOOTNOTE = /^RR (\d+\.\d+[A-Z]*)$/;
const RR_ROW = /^RR Art\.5 (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) (kHz|MHz|GHz) R([123])$/;
const OBSERVATION = /^([A-Z][A-Z0-9_]+):([A-Z]{3}):(\d{4})$/;
const INDICATOR = /^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$/;
const LIAISON = /^IETF-LS-(\d+)$/;
const CITATION_EDGE = /^(.+?) -> (.+?)(?: \(([^()]+)\))?$/;
const CLAUSE = /^(.+?) \u00A7\s?(.+)$/;

/**
 * A readable name for an anchor. `data` is the result of the lookup that returned it, used to turn
 * an indicator code or a country code into its name. Unknown formats are returned unchanged.
 */
export function describeAnchor(anchor: string, data?: JsonValue, documentTitle?: (id: string) => string | null): string {
  let match = RR_FOOTNOTE.exec(anchor);
  if (match) {
    return `Radio Regulations, footnote ${match[1]}`;
  }
  match = RR_ROW.exec(anchor);
  if (match) {
    return `Radio Regulations, Article 5: ${spaced(match[1] ?? "")} to ${spaced(match[2] ?? "")} ${match[3]}, Region ${match[4]}`;
  }
  match = OBSERVATION.exec(anchor);
  if (match) {
    const [, code = "", iso3 = "", year] = match;
    const indicator = nameOf(data, INDICATOR_KEYS, INDICATOR_NAMES, code) ?? `ITU statistic ${code}`;
    const country = nameOf(data, COUNTRY_KEYS, COUNTRY_NAMES, iso3) ?? iso3;
    return `${indicator}: ${country}, ${year}`;
  }
  if (INDICATOR.test(anchor)) {
    const indicator = nameOf(data, INDICATOR_KEYS, INDICATOR_NAMES, anchor);
    return indicator ? `${indicator} (definition of the statistic)` : `ITU statistic ${anchor}`;
  }
  match = LIAISON.exec(anchor);
  if (match) {
    return `Liaison statement ${match[1]}`;
  }
  match = CITATION_EDGE.exec(anchor);
  if (match) {
    return `${match[1]} cites ${match[2]}${match[3] ? `, edition ${match[3]}` : ""}`;
  }
  match = CLAUSE.exec(anchor);
  if (match) {
    return `${match[1]}, clause ${match[2]}`;
  }
  if (/^https:\/\//i.test(anchor)) {
    return shortUrl(anchor);
  }
  const title = documentTitle?.(anchor) ?? null;
  return title ? `${anchor}: ${title}` : anchor;
}

export interface Source {
  /** Number shown in the answer, starting at 1. */
  n: number;
  anchor: string;
  label: string;
  /** Where the record comes from, for example "ITU Radio Regulations, edition of 2024". */
  origin: string | null;
  url: string | null;
  callId: string | null;
  tool: string | null;
}

/** The sources of a turn: every anchor of the answer that a lookup result backs, numbered in text order. */
export function sourcesOf(turn: TurnState): Source[] {
  const sources: Source[] = [];
  const titleOf = (id: string): string | null => turn.graph?.nodes.find((node) => node.id === id)?.title ?? null;
  for (const anchor of citedAnchors(turn.answer)) {
    const citation = resolveCitation(turn, anchor);
    if (citation.status !== "anchored") {
      continue;
    }
    const call = turn.toolCalls.find((candidate) => candidate.callId === citation.callId);
    const envelope = call?.result?.envelope;
    sources.push({
      n: sources.length + 1,
      anchor,
      label: describeAnchor(anchor, envelope?.data ?? undefined, titleOf),
      origin: plainSourceName(envelope?.provenance?.source_system),
      // The gateway reports the official page with the citation; an older recording may not have it.
      url: citation.sourceUrl ?? safeExternalUrl(anchor) ?? anchorSourceUrls(envelope).get(anchor) ?? null,
      callId: citation.callId,
      tool: citation.tool,
    });
  }
  return sources;
}
