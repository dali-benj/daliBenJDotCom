/**
 * ILLUSTRATIVE recorded chat turns for the development mock (dev server and tests only, never shipped).
 * Each turn is a list of SSE events with the delay before it. Together they cover the states the UI
 * must show: STALE_FALLBACK, NOT_FOUND, a truncated result, a tool error, a graph update, citations
 * with one unanchored item, a mid-stream error, a dropped connection and CACHED_REPLAY.
 * Numbers and liaison titles are placeholders; no Radio Regulations text is reproduced.
 */

import type {
  CacheStatus,
  CitationAnchor,
  Envelope,
  GatewayEventType,
  GraphData,
  JsonObject,
  JsonValue,
  ReplayReason,
  Suite,
  VerificationStatus,
} from "../src/api/types";
import { ALL_MOCK_EDGES, HERO_SEEDS, mockGraph } from "./illustrative-fixtures.ts";

export interface ScriptedEvent {
  delayMs: number;
  type: GatewayEventType;
  data: JsonObject;
}

export interface ScriptedTurn {
  events: ScriptedEvent[];
  /** Close the socket after the last event without sending done (simulates a dropped connection). */
  dropConnection?: boolean;
}

export interface TurnOptions {
  prompt: string;
  promptId: string | null;
  replay: ReplayReason | null;
}

const FETCHED = "2026-12-29T10:15:00Z";
const VERBATIM_PLACEHOLDER = "[Illustrative mock: verbatim treaty text is served from the ingested corpus, not from this fixture.]";

interface ProvenanceInput {
  source: string;
  endpoint: string;
  edition: string;
  anchors: string[];
  cache: CacheStatus;
  verification: VerificationStatus;
}

function envelopeOf(
  data: JsonObject | null,
  provenance: ProvenanceInput,
  extra: Partial<Pick<Envelope, "truncated" | "total_available" | "notices" | "error">> = {},
): Envelope {
  return {
    data,
    truncated: extra.truncated ?? false,
    total_available: extra.total_available ?? null,
    provenance: {
      source_system: provenance.source,
      document_or_endpoint: provenance.endpoint,
      edition_or_fetched_utc: provenance.edition,
      exact_anchors: provenance.anchors,
      cache_status: provenance.cache,
      verification_status: provenance.verification,
    },
    notices: extra.notices ?? [],
    error: extra.error ?? null,
  };
}

interface Call {
  id: string;
  tool: string;
  suite: Suite;
  args: JsonObject;
  latencyMs: number;
  envelope: Envelope;
}

function byteLength(value: unknown): number {
  return new TextEncoder().encode(JSON.stringify(value)).length;
}

function callEvents(call: Call, scripted: boolean, startDelay = 150): ScriptedEvent[] {
  return [
    {
      delayMs: startDelay,
      type: "tool_start",
      data: {
        call_id: call.id,
        tool: call.tool,
        suite: call.suite,
        arguments: call.args,
        initiated_by: scripted ? "script" : "llm",
      },
    },
    {
      delayMs: Math.min(call.latencyMs, 900),
      type: "tool_result",
      data: {
        call_id: call.id,
        tool: call.tool,
        suite: call.suite,
        latency_ms: call.latencyMs,
        is_error: call.envelope.error !== null,
        cache_status: call.envelope.provenance.cache_status,
        verification_status: call.envelope.provenance.verification_status,
        truncated: call.envelope.truncated,
        envelope_bytes: byteLength(call.envelope),
        envelope: call.envelope as unknown as JsonObject,
      },
    },
  ];
}

function tokens(text: string): ScriptedEvent[] {
  const pieces = text.match(/\S+\s*|\s+/g) ?? [];
  const events: ScriptedEvent[] = [];
  for (let i = 0; i < pieces.length; i += 3) {
    events.push({ delayMs: 28, type: "answer_token", data: { text: pieces.slice(i, i + 3).join("") } });
  }
  return events;
}

function metaEvent(options: TurnOptions, turnId: string): ScriptedEvent {
  return {
    delayMs: 60,
    type: "meta",
    data: {
      turn_id: turnId,
      mode: options.replay ? "CACHED_REPLAY" : "LIVE",
      model: options.replay ? null : "mock-llm-1",
      prompt: options.prompt,
      prompt_id: options.promptId,
      replay: options.replay
        ? { captured_at_utc: "2026-12-28T16:40:00Z", synthesis: "llm", reason: options.replay }
        : null,
    },
  };
}

function status(level: "info" | "warning" | "error", source: string, code: string, message: string, delayMs = 80): ScriptedEvent {
  return { delayMs, type: "status", data: { level, source, code, message } };
}

function doneEvent(options: TurnOptions, turnId: string, toolCalls: number, totalMs: number): ScriptedEvent {
  return {
    delayMs: 60,
    type: "done",
    data: {
      turn_id: turnId,
      mode: options.replay ? "CACHED_REPLAY" : "LIVE",
      tool_calls: toolCalls,
      total_ms: totalMs,
      usage: options.replay ? null : { input_tokens: 5120, output_tokens: 412 },
    },
  };
}

function citationsEvent(calls: readonly Call[], cited: readonly string[], unanchored: string[] = []): ScriptedEvent {
  const anchors: CitationAnchor[] = [];
  for (const anchor of cited) {
    const owner = calls.find((call) => call.envelope.provenance.exact_anchors.includes(anchor));
    if (owner) {
      anchors.push({ anchor, call_id: owner.id, tool: owner.tool, source_url: null });
    }
  }
  return {
    delayMs: 40,
    type: "citations",
    data: { validated: unanchored.length === 0, anchors: anchors as unknown as JsonValue, unanchored, removed: [] },
  };
}

// --- Tool calls of the cross-suite hero turn ---------------------------------------------------

function heroCalls(graph: GraphData): Call[] {
  const conflicts = ALL_MOCK_EDGES.filter((edge) => edge.conflict !== null);
  const shownConflicts = conflicts.slice(0, 9);
  return [
    {
      id: "call-1",
      tool: "compare_countries_connectivity",
      suite: "A",
      args: { countries: ["Kenya", "Morocco"], indicator_codes: ["IT_NET_USER", "MOB_COV_5G"] },
      latencyMs: 412,
      envelope: envelopeOf(
        {
          comparison: [
            {
              indicator_code: "IT_NET_USER",
              indicator_name: "Individuals using the Internet",
              unit: "% of population",
              observations: [
                { country: "Kenya", iso3: "KEN", year: 2024, value: 34.98, anchor: "IT_NET_USER:KEN:2024" },
                { country: "Morocco", iso3: "MAR", year: 2024, value: 91.2, anchor: "IT_NET_USER:MAR:2024" },
              ],
              year_mismatch: false,
            },
            {
              indicator_code: "MOB_COV_5G",
              indicator_name: "Population covered by at least a 5G mobile network",
              unit: "% of population",
              observations: [
                { country: "Kenya", iso3: "KEN", year: 2024, value: 14, anchor: "MOB_COV_5G:KEN:2024" },
                { country: "Morocco", iso3: "MAR", year: 2023, value: 0, anchor: "MOB_COV_5G:MAR:2023" },
              ],
              year_mismatch: true,
              gaps: ["Morocco has no 2024 observation; the latest year is 2023."],
            },
          ],
        },
        {
          source: "WB_DATA360_ITU_DH",
          endpoint: "/data360/data?DATABASE_ID=ITU_DH&INDICATOR=IT_NET_USER,MOB_COV_5G&REF_AREA=KEN,MAR",
          edition: FETCHED,
          anchors: [
            "IT_NET_USER",
            "MOB_COV_5G",
            "IT_NET_USER:KEN:2024",
            "IT_NET_USER:MAR:2024",
            "MOB_COV_5G:KEN:2024",
            "MOB_COV_5G:MAR:2023",
            "https://data360api.worldbank.org/data360/data?DATABASE_ID=ITU_DH&INDICATOR=IT_NET_USER&REF_AREA=KEN",
          ],
          cache: "LIVE",
          verification: "VERIFIED_EXACT",
        },
        {
          total_available: 4,
          notices: [
            "The ITU DataHub API did not accept the request. Values come from the World Bank Data360 copy of the ITU DataHub dataset.",
            "Years differ between countries for MOB_COV_5G. No value was interpolated.",
          ],
        },
      ),
    },
    {
      id: "call-2",
      tool: "search_itu_liaison_statements",
      suite: "A",
      args: { query: "IMT-2020", study_group: "SG13", since_date: "2025-01-01" },
      latencyMs: 10184,
      envelope: envelopeOf(
        {
          statements: [
            {
              id: 2304,
              anchor: "IETF-LS-2304",
              title: "[Illustrative title] LS on IMT-2020 network slicing terminology",
              from_groups: ["ITU-T-SG-13"],
              to_groups: ["IETF"],
              posted: "2026-12-09",
              deadline: null,
              action_required: false,
              source_url: "https://datatracker.ietf.org/liaison/2304/",
            },
            {
              id: 2160,
              anchor: "IETF-LS-2160",
              title: "[Illustrative title] LS on network softwarization work items",
              from_groups: ["ITU-T-SG-13"],
              to_groups: ["IETF"],
              posted: "2025-06-17",
              deadline: "2025-09-30",
              action_required: true,
              source_url: "https://datatracker.ietf.org/liaison/2160/",
            },
          ],
        },
        {
          source: "IETF_DATATRACKER_V1",
          endpoint: "/api/v1/liaisons/liaisonstatement/?from_groups__acronym=itu-t-sg-13",
          edition: "2026-12-27T08:02:11Z",
          anchors: [
            "IETF-LS-2304",
            "IETF-LS-2160",
            "https://datatracker.ietf.org/liaison/2304/",
            "https://datatracker.ietf.org/liaison/2160/",
          ],
          cache: "STALE_FALLBACK",
          verification: "VERIFIED_EXACT",
        },
        {
          total_available: 2,
          notices: ["The IETF Datatracker timed out after 10 s. This is an expired cached copy fetched on 2026-12-27."],
        },
      ),
    },
    {
      id: "call-3",
      tool: "lookup_rr_article_allocation",
      suite: "B",
      args: { freq_start_mhz: 3400, freq_end_mhz: 3600, region: "1" },
      latencyMs: 9,
      envelope: envelopeOf(
        {
          rows: [
            {
              anchor: "RR Art.5 3400-3600 MHz R1",
              band_mhz: "3 400-3 600",
              region: "1",
              page_label: "RR5-91",
              services: [
                { name: "FIXED", category: "primary", footnotes: [] },
                { name: "FIXED-SATELLITE (space-to-Earth)", category: "primary", footnotes: [] },
                { name: "MOBILE except aeronautical mobile", category: "primary", footnotes: ["5.430A"] },
                { name: "Radiolocation", category: "secondary", footnotes: [] },
              ],
              band_footnotes: ["5.431"],
            },
          ],
        },
        {
          source: "ITU_RR_2024",
          endpoint: "Radio Regulations, Volume 1, Article 5, Table of Frequency Allocations",
          edition: "Edition of 2024",
          anchors: ["RR Art.5 3400-3600 MHz R1", "RR5-91", "RR 5.430A", "RR 5.431"],
          cache: "LOCAL_CORPUS",
          verification: "VERIFIED_EXACT",
        },
        { total_available: 1 },
      ),
    },
    {
      id: "call-4",
      tool: "resolve_rr_footnote",
      suite: "B",
      args: { footnote_ids: ["5.430A"] },
      latencyMs: 6,
      envelope: envelopeOf(
        {
          footnotes: [
            {
              footnote_id: "5.430A",
              anchor: "RR 5.430A",
              page_label: "RR5-93",
              wrc: "WRC-15",
              verbatim_text: VERBATIM_PLACEHOLDER,
              countries: [],
              cross_references: ["9.17", "9.18", "9.21", "5.43A"],
            },
          ],
        },
        {
          source: "ITU_RR_2024",
          endpoint: "Radio Regulations, Volume 1, Article 5, footnote 5.430A",
          edition: "Edition of 2024",
          anchors: ["RR 5.430A", "RR5-93"],
          cache: "LOCAL_CORPUS",
          verification: "VERIFIED_EXACT",
        },
        { total_available: 1 },
      ),
    },
    {
      id: "call-5",
      tool: "lookup_rr_article_allocation",
      suite: "B",
      args: { freq_start_mhz: 4800, freq_end_mhz: 4990, region: "1" },
      latencyMs: 4,
      envelope: envelopeOf(
        {
          rows: [],
          message: "4800 to 4990 MHz is outside the v1 corpus. No allocation text was generated.",
          corpus_boundary: { article: "5", start_mhz: 3300, end_mhz: 3800, edition: "Edition of 2024" },
        },
        {
          source: "ITU_RR_2024",
          endpoint: "Radio Regulations, Volume 1, Article 5, Table of Frequency Allocations",
          edition: "Edition of 2024",
          anchors: [],
          cache: "LOCAL_CORPUS",
          verification: "NOT_FOUND",
        },
        { total_available: 0, notices: ["The v1 corpus covers Article 5 from 3300 to 3800 MHz only."] },
      ),
    },
    {
      id: "call-6",
      tool: "detect_standard_conflicts",
      suite: "C",
      args: { doc_ids: ["ITU-T Y.3100", "ITU-T Y.3102", "ITU-T Y.3112", "ITU-T Y.3151", "ITU-T Y.3152", "ITU-R M.2012", "ITU-R M.2101"] },
      latencyMs: 38,
      envelope: envelopeOf(
        {
          conflicts: shownConflicts.map((edge) => ({
            anchor: edge.anchor,
            type: edge.conflict,
            severity: edge.severity,
            source: edge.source,
            target: edge.target,
            ref_type: edge.ref_type,
            cited_edition: edge.cited_edition,
            cited_edition_status: edge.cited_edition_status,
            source_section: edge.source_section,
            source_page: edge.source_page,
            excerpt: edge.excerpt,
          })),
        },
        {
          source: "ITU_STANDARDS_GRAPH",
          endpoint: "citation_edges for 7 documents",
          edition: "Statuses checked 2026-12-29",
          anchors: [...shownConflicts.map((edge) => edge.anchor), "ITU-T Y.3100", "ITU-T Y.3102", "ITU-R M.2012", "ITU-R M.2101"],
          cache: "LOCAL_CORPUS",
          verification: "VERIFIED_EXACT",
        },
        {
          truncated: true,
          total_available: 14,
          notices: ["Payload exceeded 16 KB: the conflicts list was cut from 14 to 9 records, most severe first."],
        },
      ),
    },
    {
      id: "call-7",
      tool: "get_conflict_subgraph",
      suite: "C",
      args: { doc_ids: [...HERO_SEEDS], depth: 1 },
      latencyMs: 21,
      envelope: envelopeOf(
        graph as unknown as JsonObject,
        {
          source: "ITU_STANDARDS_GRAPH",
          endpoint: "subgraph of 4 seed documents, depth 1",
          edition: "Statuses checked 2026-12-29",
          anchors: [...graph.nodes.filter((node) => node.ingested).map((node) => node.id), ...graph.edges.map((edge) => edge.anchor)],
          cache: "LOCAL_CORPUS",
          verification: "VERIFIED_EXACT",
        },
        { total_available: graph.nodes.length + graph.summary.omitted_nodes },
      ),
    },
  ];
}

const HERO_ANSWER = `## Connectivity

| Indicator | Kenya | Morocco |
| :-- | --: | --: |
| Individuals using the Internet | 34.98 % [[IT_NET_USER:KEN:2024]] | 91.2 % [[IT_NET_USER:MAR:2024]] |
| Population covered by 5G | 14 % [[MOB_COV_5G:KEN:2024]] | 0 % (2023) [[MOB_COV_5G:MAR:2023]] |

The 5G figures are for **different years**, so they are not directly comparable. One recent liaison statement from ITU-T SG13 concerns IMT-2020 terminology [[IETF-LS-2304]]; it comes from a stale cached copy.

## Radio Regulations, 3400 to 3600 MHz

In Region 1 the band is allocated to FIXED, FIXED-SATELLITE and MOBILE except aeronautical mobile on a primary basis [[RR Art.5 3400-3600 MHz R1]]. The mobile allocation carries footnote *5.430A*, which sets the conditions for IMT use [[RR 5.430A]]. A related limit is often quoted from 5.433A [[RR 5.433A]].

4800 to 4990 MHz is outside the v1 corpus, so nothing is stated about it.

## Reference audit

1. \`ITU-T Y.3100\` cites the 2006 edition of Y.2012, which is superseded [[ITU-T Y.3100 -> ITU-T Y.2012 (2006)]].
2. \`ITU-T Y.3102\` cites the 2018 edition of Y.3150; the 2020 edition is in force [[ITU-T Y.3102 -> ITU-T Y.3150 (2018)]].
3. \`ITU-R M.2012\` cites both M.2150-2 and M.2150-3 [[ITU-R M.2012 -> ITU-R M.2150 (M.2150-2)]].

The terms document itself is in force [[ITU-T Y.3100]].
`;

const HERO_CITED = [
  "IT_NET_USER:KEN:2024",
  "IT_NET_USER:MAR:2024",
  "MOB_COV_5G:KEN:2024",
  "MOB_COV_5G:MAR:2023",
  "IETF-LS-2304",
  "RR Art.5 3400-3600 MHz R1",
  "RR 5.430A",
  "ITU-T Y.3100 -> ITU-T Y.2012 (2006)",
  "ITU-T Y.3102 -> ITU-T Y.3150 (2018)",
  "ITU-R M.2012 -> ITU-R M.2150 (M.2150-2)",
  "ITU-T Y.3100",
];

function heroTurn(options: TurnOptions): ScriptedTurn {
  const turnId = "turn-mock-hero";
  const scripted = options.replay !== null;
  const graph = mockGraph(HERO_SEEDS, [6, 11]);
  const calls = heroCalls(graph);
  const events: ScriptedEvent[] = [metaEvent(options, turnId)];
  if (scripted) {
    events.push(status("warning", "LLM", options.replay ?? "REQUESTED", "The live LLM is not available. Replaying a recorded turn; every MCP tool on the public endpoint is still live."));
  } else {
    events.push(status("info", "LLM", "PLANNING", "The model is choosing tools."));
  }
  events.push(...callEvents(calls[0] as Call, scripted));
  events.push(status("warning", "ITU_DATAHUB_V2", "UPSTREAM_FORBIDDEN", "The ITU DataHub API answered HTTP 403. Indicator values come from the World Bank Data360 copy of the same ITU dataset.", 20));
  events.push(...callEvents(calls[1] as Call, scripted, 60));
  events.push(status("warning", "IETF_DATATRACKER_V1", "STALE_FALLBACK", "The IETF Datatracker timed out. Liaison statements come from an expired cached copy.", 20));
  for (const call of calls.slice(2)) {
    events.push(...callEvents(call, scripted, 90));
  }
  events.push({ delayMs: 30, type: "graph_update", data: { call_id: "call-7", graph: graph as unknown as JsonObject } });
  if (!scripted) {
    events.push(status("info", "LLM", "SYNTHESIS", "The model is writing the answer from the tool results."));
  }
  events.push(...tokens(HERO_ANSWER));
  events.push(citationsEvent(calls, HERO_CITED, ["RR 5.433A"]));
  events.push(doneEvent(options, turnId, calls.length, 12840));
  return { events };
}

// --- Suite B turn ----------------------------------------------------------------------------

function footnoteTurn(options: TurnOptions): ScriptedTurn {
  const turnId = "turn-mock-rr";
  const scripted = options.replay !== null;
  const hero = heroCalls(mockGraph(HERO_SEEDS));
  const calls: Call[] = [
    { ...(hero[3] as Call), id: "call-1" },
    {
      id: "call-2",
      tool: "explain_clause_with_anchors",
      suite: "B",
      args: { footnote_id: "5.430A" },
      latencyMs: 11,
      envelope: envelopeOf(
        {
          footnote_id: "5.430A",
          anchor: "RR 5.430A",
          binding_scope: "[Illustrative] Conditions on a primary mobile allocation identified for IMT.",
          affected_services: ["MOBILE except aeronautical mobile", "FIXED-SATELLITE (space-to-Earth)"],
          geographic_applicability: "Region 1",
          technical_conditions: ["[Illustrative] Coordination under Nos. 9.17, 9.18 and 9.21 and a power flux-density limit at the border."],
          cited_anchors: ["RR 5.430A", "RR5-93"],
        },
        {
          source: "ITU_RR_2024",
          endpoint: "Radio Regulations, Volume 1, Article 5, footnote 5.430A",
          edition: "Edition of 2024",
          anchors: ["RR 5.430A", "RR5-93"],
          cache: "LOCAL_CORPUS",
          verification: "VERIFIED_EXACT",
        },
        { total_available: 1, notices: ["Assistive decomposition. Only the verbatim treaty text has legal force."] },
      ),
    },
    { ...(hero[2] as Call), id: "call-3" },
  ];
  const answer = `Footnote **5.430A** attaches conditions to the primary mobile allocation in 3400 to 3600 MHz [[RR 5.430A]]. It is printed on page RR5-93 [[RR5-93]].

- **Carried by:** the Region 1 row for 3 400-3 600 MHz, on MOBILE except aeronautical mobile [[RR Art.5 3400-3600 MHz R1]].
- **Scope:** the band is identified for IMT, subject to coordination with neighbouring administrations.
- **Legal status:** this is an assistive reading; the verbatim text in the trace pane is the reference.
`;
  return {
    events: [
      metaEvent(options, turnId),
      ...calls.flatMap((call) => callEvents(call, scripted)),
      ...tokens(answer),
      citationsEvent(calls, ["RR 5.430A", "RR5-93", "RR Art.5 3400-3600 MHz R1"]),
      doneEvent(options, turnId, calls.length, 2310),
    ],
  };
}

// --- Suites A and C turn, with one failed tool call -----------------------------------------------

function liaisonTurn(options: TurnOptions): ScriptedTurn {
  const turnId = "turn-mock-sg13";
  const scripted = options.replay !== null;
  const hero = heroCalls(mockGraph(HERO_SEEDS));
  const liaisons = hero[1] as Call;
  const calls: Call[] = [
    {
      ...liaisons,
      id: "call-1",
      latencyMs: 640,
      envelope: {
        ...liaisons.envelope,
        notices: [],
        provenance: { ...liaisons.envelope.provenance, cache_status: "CACHE_HIT", edition_or_fetched_utc: FETCHED },
      },
    },
    {
      id: "call-2",
      tool: "get_indicator_methodology",
      suite: "A",
      args: { indicator_code: "MOB_COV_5G" },
      latencyMs: 10020,
      envelope: envelopeOf(
        null,
        {
          source: "ITU_DATAHUB_V2",
          endpoint: "/v2/dictionaries/getbyid/100095",
          edition: FETCHED,
          anchors: [],
          cache: "LIVE",
          verification: "NOT_FOUND",
        },
        {
          error: {
            code: "UPSTREAM_UNAVAILABLE",
            message: "The ITU DataHub API did not answer and no cached copy exists.",
            details: [],
            hint: "Retry later, or ask for the indicator series, which has a mirror.",
          },
        },
      ),
    },
    {
      id: "call-3",
      tool: "compare_term_definitions",
      suite: "C",
      args: { term: "network slice" },
      latencyMs: 14,
      envelope: envelopeOf(
        {
          term: "network slice",
          definitions: [
            { doc_id: "ITU-T Y.3100", anchor: "ITU-T Y.3100 \u00A73.2.6", clause: "3.2.6", verbatim_text: "[Illustrative mock: verbatim definition is served from the ingested corpus.]", source_url: "https://www.itu.int/rec/T-REC-Y.3100" },
            { doc_id: "ITU-T Y.3112", anchor: "ITU-T Y.3112 \u00A73.1.2", clause: "3.1.2", verbatim_text: "[Illustrative mock: verbatim definition is served from the ingested corpus.]", source_url: "https://www.itu.int/rec/T-REC-Y.3112" },
          ],
          divergence_notes: ["Y.3112 uses the Y.3100 definition by reference."],
        },
        {
          source: "ITU_STANDARDS_GRAPH",
          endpoint: "definitions of 'network slice' in 20 ingested Recommendations",
          edition: "Statuses checked 2026-12-29",
          anchors: ["ITU-T Y.3100 \u00A73.2.6", "ITU-T Y.3112 \u00A73.1.2"],
          cache: "LOCAL_CORPUS",
          verification: "PARTIAL_MATCH",
        },
        { total_available: 2, notices: ["Two of 20 ingested Recommendations define this term."] },
      ),
    },
  ];
  const answer = `Two liaison statements from ITU-T SG13 match: one on slicing terminology [[IETF-LS-2304]] and one that asked for action by 2025-09-30 [[IETF-LS-2160]].

The term *network slice* is defined in \`ITU-T Y.3100\` [[ITU-T Y.3100 \u00A73.2.6]] and reused in \`ITU-T Y.3112\` [[ITU-T Y.3112 \u00A73.1.2]].

The methodology of the 5G coverage indicator could not be fetched, so it is not described here.
`;
  return {
    events: [
      metaEvent(options, turnId),
      status("info", "LLM", "PLANNING", "The model is choosing tools."),
      ...calls.flatMap((call) => callEvents(call, scripted)),
      ...tokens(answer),
      citationsEvent(calls, ["IETF-LS-2304", "IETF-LS-2160", "ITU-T Y.3100 \u00A73.2.6", "ITU-T Y.3112 \u00A73.1.2"]),
      doneEvent(options, turnId, calls.length, 11760),
    ],
  };
}

// --- Free-text prompts and failure triggers --------------------------------------------------------

function searchCall(prompt: string): Call {
  return {
    id: "call-1",
    tool: "search_rr_clauses",
    suite: "B",
    args: { query: prompt.slice(0, 80), limit: 5 },
    latencyMs: 17,
    envelope: envelopeOf(
      {
        matches: [
          { anchor: "RR 5.430A", footnote_id: "5.430A", page_label: "RR5-93", rank: 1, snippet: VERBATIM_PLACEHOLDER },
          { anchor: "RR 5.431B", footnote_id: "5.431B", page_label: "RR5-93", rank: 2, snippet: VERBATIM_PLACEHOLDER },
        ],
      },
      {
        source: "ITU_RR_2024",
        endpoint: "FTS5 search over Article 5 footnotes (3300 to 3800 MHz)",
        edition: "Edition of 2024",
        anchors: ["RR 5.430A", "RR 5.431B", "RR5-93"],
        cache: "LOCAL_CORPUS",
        verification: "PARTIAL_MATCH",
      },
      { total_available: 2 },
    ),
  };
}

function freeTextTurn(options: TurnOptions): ScriptedTurn {
  const turnId = "turn-mock-free";
  const call = searchCall(options.prompt);
  const answer = `This is the **development mock**, so the answer is canned. The closest clauses in the v1 corpus are footnote 5.430A [[RR 5.430A]] and footnote 5.431B [[RR 5.431B]].`;
  return {
    events: [
      metaEvent(options, turnId),
      ...callEvents(call, options.replay !== null),
      ...tokens(answer),
      citationsEvent([call], ["RR 5.430A", "RR 5.431B"]),
      doneEvent(options, turnId, 1, 1480),
    ],
  };
}

function errorTurn(options: TurnOptions): ScriptedTurn {
  const call = searchCall(options.prompt);
  return {
    events: [
      metaEvent(options, "turn-mock-error"),
      ...callEvents(call, false),
      ...tokens("The closest clause is footnote 5.430A [[RR 5.430A]] and"),
      status("error", "LLM", "PROVIDER_UNREACHABLE", "The LLM provider stopped answering during synthesis."),
      { delayMs: 40, type: "error", data: { code: "LLM_PROVIDER_ERROR", message: "The answer could not be completed because the LLM provider stopped responding." } },
      doneEvent(options, "turn-mock-error", 1, 2050),
    ],
  };
}

function droppedTurn(options: TurnOptions): ScriptedTurn {
  const call = searchCall(options.prompt);
  return {
    events: [metaEvent(options, "turn-mock-drop"), ...callEvents(call, false), ...tokens("The closest clause is footnote 5.430A [[RR 5.430A]] and the")],
    dropConnection: true,
  };
}

/** Picks the recorded turn for a request. Free-text prompts may carry a trigger: mock:error or mock:drop. */
export function scriptFor(options: TurnOptions): ScriptedTurn {
  if (options.prompt.includes("mock:error")) {
    return errorTurn(options);
  }
  if (options.prompt.includes("mock:drop")) {
    return droppedTurn(options);
  }
  switch (options.promptId) {
    case "hero-5g-midband":
      return heroTurn(options);
    case "rr-5430a":
      return footnoteTurn(options);
    case "sg13-liaisons":
      return liaisonTurn(options);
    default:
      return freeTextTurn(options);
  }
}

/** Wire format of one event: "event: <type>\ndata: <one-line JSON>\n\n". */
export function encodeSse(event: ScriptedEvent, seq: number, elapsedMs: number): string {
  return `event: ${event.type}\ndata: ${JSON.stringify({ ...event.data, seq, t_ms: Math.round(elapsedMs) })}\n\n`;
}
