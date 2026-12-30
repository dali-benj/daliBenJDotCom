/**
 * Human-readable wording for machine codes shown in the UI (REQ-UI-006, REQ-US-004).
 * Status is never shown by colour alone: each code maps to a text label used next to its icon.
 */

import type { CacheStatus, ConflictKind, ReplayReason, Suite, VerificationStatus } from "../api/types";

/** LIM-05: shown under the question box and in the scope dialog. */
export const LEGAL_NOTICE =
  "Plain-language explanations of Radio Regulations clauses are assistive interpretations. Only the verbatim treaty text and official ITU publications have legal force.";

export const SUITE_NAMES: Readonly<Record<Suite, string>> = {
  A: "Live Data MCP Bridge",
  B: "Radio Regulations Clause Translator",
  C: "Cross-Standard Conflict Mapper",
};

const SOURCE_NAMES: Readonly<Record<string, string>> = {
  ITU_DATAHUB_V2: "ITU DataHub API v2",
  WB_DATA360_ITU_DH: "World Bank Data360 (mirror of the ITU DataHub dataset)",
  IETF_DATATRACKER_V1: "IETF Datatracker API v1",
  ITU_RR_2024: "ITU Radio Regulations, Edition of 2024 (local corpus)",
  ITU_STANDARDS_GRAPH: "Citation graph of ingested ITU Recommendations (local corpus)",
  ONE_ITU_GATEWAY: "Gateway",
  GATEWAY: "Gateway",
  MCP: "MCP server",
  LLM: "LLM provider",
};

export function sourceName(source: string): string {
  return SOURCE_NAMES[source] ?? source;
}

export const CACHE_LABELS: Readonly<Record<CacheStatus, { label: string; help: string }>> = {
  LIVE: { label: "Fetched live", help: "Fetched from the upstream API during this call" },
  CACHE_HIT: { label: "From cache", help: "Served from the gateway cache, still within its time to live" },
  LOCAL_CORPUS: { label: "Local copy", help: "Read from the offline corpus built from official documents" },
  STALE_FALLBACK: { label: "Expired copy", help: "Upstream failed; an expired cached copy was served" },
};

export const VERIFICATION_LABELS: Readonly<Record<VerificationStatus, { label: string; help: string }>> = {
  VERIFIED_EXACT: { label: "Exact match", help: "Matches the source record or verbatim text exactly" },
  PARTIAL_MATCH: { label: "Partial match", help: "Only part of the request matched the source" },
  NOT_FOUND: { label: "Not found", help: "Nothing in the source or corpus matched; no text was made up" },
};

export const CONFLICT_LABELS: Readonly<Record<ConflictKind, { label: string; explanation: string }>> = {
  SUPERSEDED_REFERENCE: {
    label: "Replaced edition",
    explanation:
      "The citing document points to an edition that ITU lists as superseded. A newer edition is in force, so the citation points at replaced text.",
  },
  VERSION_DRIFT: {
    label: "Inconsistent edition",
    explanation:
      "Documents in this set cite different editions of the same document, or the cited year matches no edition on the ITU page. The citation is valid but inconsistent.",
  },
  UNRESOLVED_REFERENCE: {
    label: "Not matched",
    explanation:
      "The cited document or edition could not be matched to a published record, so its status is not verified.",
  },
};

/** What each gateway tool does, in words for a reader who has never heard of the tools. */
const TOOL_ACTIONS: Readonly<Record<string, string>> = {
  search_ict_indicators: "Searching the ITU statistics catalogue",
  get_country_indicator_series: "Reading a country's statistics over time",
  compare_countries_connectivity: "Comparing countries on connectivity statistics",
  get_indicator_methodology: "Reading how a statistic is measured",
  search_itu_liaison_statements: "Searching the messages between ITU and the IETF",
  lookup_rr_article_allocation: "Reading the Radio Regulations frequency table",
  resolve_rr_footnote: "Reading Radio Regulations footnotes",
  search_rr_clauses: "Searching the Radio Regulations footnotes",
  explain_clause_with_anchors: "Reading a Radio Regulations footnote in full",
  trace_normative_refs: "Listing the documents a standard cites",
  detect_standard_conflicts: "Checking standards for outdated citations",
  compare_term_definitions: "Comparing how standards define a term",
  get_conflict_subgraph: "Mapping the citations between standards",
};

export function toolAction(tool: string): string {
  return TOOL_ACTIONS[tool] ?? `Running ${tool}`;
}

/** Short names of the data sources, for the list of sources under an answer. */
const PLAIN_SOURCES: Readonly<Record<string, string>> = {
  ITU_DATAHUB_V2: "ITU DataHub statistics",
  WB_DATA360_ITU_DH: "ITU DataHub statistics, read from the World Bank mirror",
  IETF_DATATRACKER_V1: "IETF Datatracker",
  ITU_RR_2024: "ITU Radio Regulations, edition of 2024",
  ITU_STANDARDS_GRAPH: "ITU Recommendations",
};

export function plainSourceName(source: string | null | undefined): string | null {
  return source ? (PLAIN_SOURCES[source] ?? null) : null;
}

const REPLAY_REASONS: Readonly<Record<ReplayReason, string>> = {
  NO_API_KEY: "no language model is connected",
  DAILY_BUDGET_EXHAUSTED: "the daily budget for live answers is used up",
  PROVIDER_UNREACHABLE: "the language model service could not be reached",
  REQUESTED: "a recording was requested",
};

export function replayReason(reason: string): string {
  return REPLAY_REASONS[reason as ReplayReason] ?? "the language model is not available";
}

/** "2026-12-29T10:15:00Z" -> "2026-12-29 10:15 UTC". Falls back to the input for other formats. */
export function formatUtc(value: string | null | undefined): string {
  if (!value) {
    return "unknown";
  }
  const match = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|\+00:00)$/.exec(value);
  return match ? `${match[1]} ${match[2]} UTC` : value;
}

export function formatBytes(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

export function formatLatency(ms: number): string {
  return ms >= 10_000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

/** Duration of a whole turn: "5.6 s", or "less than a second". */
export function formatDuration(ms: number): string {
  return ms < 1000 ? "less than a second" : `${(ms / 1000).toFixed(1)} s`;
}

/** "3300-3800 MHz" with an en dash and no decimals for whole numbers. */
export function formatBand(startMhz: number, endMhz: number): string {
  return `${startMhz}\u2013${endMhz} MHz`;
}

/** A wait in words: "20 s", "12 min" or "5 h 10 min". Minutes are rounded up, so the wait is never understated. */
export function formatWait(seconds: number): string {
  if (seconds < 60) {
    return `${Math.max(0, Math.ceil(seconds))} s`;
  }
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) {
    return `${minutes} min`;
  }
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest === 0 ? `${hours} h` : `${hours} h ${rest} min`;
}

/** Error code of the gateway when a visitor has used the questions of the day. */
export const DAILY_LIMIT_CODE = "DAILY_LIMIT_REACHED";
