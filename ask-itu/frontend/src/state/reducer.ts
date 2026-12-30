/**
 * Pure reducer that turns SSE events of one chat turn into view state
 * (REQ-UI-002, REQ-UI-006, REQ-FN-402). No I/O and no clock: everything it needs is in the action.
 */

import type {
  CacheStatus,
  CitationAnchor,
  Envelope,
  GatewayEvent,
  GraphData,
  JsonObject,
  Mode,
  ReplayInfo,
  Suite,
  ToolResultEvent,
  VerificationStatus,
} from "../api/types";


export type TurnPhase = "idle" | "connecting" | "streaming" | "done" | "failed" | "stopped";

export interface ToolResult {
  latencyMs: number;
  isError: boolean;
  cacheStatus: CacheStatus | null;
  verificationStatus: VerificationStatus | null;
  truncated: boolean;
  envelopeBytes: number;
  envelope: Envelope;
}

export interface ToolCall {
  callId: string;
  tool: string;
  suite: Suite;
  arguments: JsonObject;
  initiatedBy: "llm" | "orchestrator" | "script";
  result: ToolResult | null;
}

export interface Banner {
  /** `${source}:${code}`: one banner per degraded source and cause. */
  id: string;
  level: "warning" | "error";
  source: string;
  code: string;
  message: string;
}

export interface TurnError {
  code: string;
  message: string;
  retryAfterS: number | null;
}

export interface Citations {
  validated: boolean;
  anchors: CitationAnchor[];
  unanchored: string[];
  removed: string[];
}

export interface TurnSummary {
  toolCalls: number;
  totalMs: number;
  usage: { input_tokens: number; output_tokens: number } | null;
}

export interface TurnState {
  phase: TurnPhase;
  prompt: string;
  promptId: string | null;
  turnId: string | null;
  mode: Mode | null;
  model: string | null;
  replay: ReplayInfo | null;
  toolCalls: ToolCall[];
  answer: string;
  citations: Citations | null;
  /** Latest info-level status message, shown as the streaming activity line. */
  activity: string | null;
  banners: Banner[];
  error: TurnError | null;
  /** The citations between standards that a lookup of this turn returned, or null when none did. */
  graph: GraphData | null;
  /** call_id of the tool call of this turn that produced `graph`, or null. */
  graphCallId: string | null;
  summary: TurnSummary | null;
}

export type TurnAction =
  | { type: "turn/started"; prompt: string; promptId: string | null }
  | { type: "turn/events"; events: readonly GatewayEvent[] }
  | { type: "turn/failed"; code: string; message: string; retryAfterS: number | null }
  | { type: "turn/interrupted" }
  | { type: "turn/stopped" }
  | { type: "banner/raised"; banner: Banner }
  | { type: "banner/dismissed"; id: string };

export const initialTurnState: TurnState = {
  phase: "idle",
  prompt: "",
  promptId: null,
  turnId: null,
  mode: null,
  model: null,
  replay: null,
  toolCalls: [],
  answer: "",
  citations: null,
  activity: null,
  banners: [],
  error: null,
  graph: null,
  graphCallId: null,
  summary: null,
};

const CACHE_STATUSES: readonly string[] = ["LIVE", "CACHE_HIT", "LOCAL_CORPUS", "STALE_FALLBACK"];
const VERIFICATION_STATUSES: readonly string[] = ["VERIFIED_EXACT", "PARTIAL_MATCH", "NOT_FOUND"];

function asCacheStatus(value: string | null | undefined): CacheStatus | null {
  return value != null && CACHE_STATUSES.includes(value) ? (value as CacheStatus) : null;
}

function asVerificationStatus(value: string | null | undefined): VerificationStatus | null {
  return value != null && VERIFICATION_STATUSES.includes(value) ? (value as VerificationStatus) : null;
}

export function isBusy(phase: TurnPhase): boolean {
  return phase === "connecting" || phase === "streaming";
}

function addBanner(banners: readonly Banner[], banner: Banner): Banner[] {
  return banners.some((existing) => existing.id === banner.id) ? [...banners] : [...banners, banner];
}

function toToolResult(event: ToolResultEvent): ToolResult {
  return {
    latencyMs: event.latency_ms,
    isError: event.is_error,
    cacheStatus: asCacheStatus(event.cache_status ?? event.envelope?.provenance?.cache_status),
    verificationStatus: asVerificationStatus(
      event.verification_status ?? event.envelope?.provenance?.verification_status,
    ),
    truncated: event.truncated,
    envelopeBytes: event.envelope_bytes,
    envelope: event.envelope,
  };
}

/** A stale or failed upstream answer raises a banner even if the backend sent no status event (SAD VC-04.2). */
function degradationBanner(event: ToolResultEvent): Banner | null {
  const source = event.envelope?.provenance?.source_system ?? "GATEWAY";
  if (event.cache_status === "STALE_FALLBACK") {
    return {
      id: `${source}:STALE_FALLBACK`,
      level: "warning",
      source,
      code: "STALE_FALLBACK",
      message: `The live source did not answer, so ${event.tool} returned an expired cached copy. Check the fetch time in its provenance.`,
    };
  }
  const errorCode = event.envelope?.error?.code;
  if (event.is_error && (errorCode === "UPSTREAM_UNAVAILABLE" || errorCode === "UPSTREAM_TIMEOUT")) {
    return {
      id: `${source}:${errorCode}`,
      level: "warning",
      source,
      code: errorCode,
      message: `The live source did not answer and no cached copy exists, so ${event.tool} returned no data. The other suites are not affected.`,
    };
  }
  return null;
}

function applyToolResult(state: TurnState, event: ToolResultEvent): TurnState {
  const result = toToolResult(event);
  const known = state.toolCalls.some((call) => call.callId === event.call_id);
  const toolCalls = known
    ? state.toolCalls.map((call) => (call.callId === event.call_id ? { ...call, result } : call))
    : [
        ...state.toolCalls,
        { callId: event.call_id, tool: event.tool, suite: event.suite, arguments: {}, initiatedBy: "orchestrator" as const, result },
      ];
  const banner = degradationBanner(event);
  return { ...state, toolCalls, banners: banner ? addBanner(state.banners, banner) : state.banners };
}

function applyEvent(state: TurnState, event: GatewayEvent): TurnState {
  switch (event.type) {
    case "meta":
      return {
        ...state,
        phase: "streaming",
        turnId: event.turn_id,
        mode: event.mode,
        model: event.model,
        replay: event.replay,
        prompt: event.prompt || state.prompt,
        promptId: event.prompt_id ?? state.promptId,
      };
    case "status":
      if (event.level === "info") {
        return { ...state, phase: "streaming", activity: event.message };
      }
      return {
        ...state,
        phase: "streaming",
        banners: addBanner(state.banners, {
          id: `${event.source}:${event.code}`,
          level: event.level,
          source: event.source,
          code: event.code,
          message: event.message,
        }),
      };
    case "tool_start":
      if (state.toolCalls.some((call) => call.callId === event.call_id)) {
        return state;
      }
      return {
        ...state,
        phase: "streaming",
        toolCalls: [
          ...state.toolCalls,
          {
            callId: event.call_id,
            tool: event.tool,
            suite: event.suite,
            arguments: event.arguments ?? {},
            initiatedBy: event.initiated_by,
            result: null,
          },
        ],
      };
    case "tool_result":
      return applyToolResult({ ...state, phase: "streaming" }, event);
    case "graph_update":
      return { ...state, phase: "streaming", graph: event.graph, graphCallId: event.call_id };
    case "answer_token":
      return { ...state, phase: "streaming", answer: state.answer + event.text, activity: null };
    case "citations":
      return {
        ...state,
        citations: {
          validated: event.validated,
          anchors: event.anchors ?? [],
          unanchored: event.unanchored ?? [],
          removed: event.removed ?? [],
        },
      };
    case "error":
      return {
        ...state,
        phase: "failed",
        activity: null,
        error: { code: event.code, message: event.message, retryAfterS: null },
      };
    case "done":
      return {
        ...state,
        // An error event followed by done stays failed: the answer is not complete.
        phase: state.phase === "failed" ? "failed" : "done",
        activity: null,
        mode: event.mode ?? state.mode,
        turnId: event.turn_id ?? state.turnId,
        summary: { toolCalls: event.tool_calls, totalMs: event.total_ms, usage: event.usage },
      };
  }
}

export function turnReducer(state: TurnState, action: TurnAction): TurnState {
  switch (action.type) {
    case "turn/started":
      return {
        ...initialTurnState,
        phase: "connecting",
        prompt: action.prompt,
        promptId: action.promptId,
      };
    case "turn/events":
      // Events that arrive after the user pressed Stop, or after a failure, are dropped.
      return isBusy(state.phase) ? action.events.reduce(applyEvent, state) : state;
    case "turn/failed":
      return {
        ...state,
        phase: "failed",
        activity: null,
        error: { code: action.code, message: action.message, retryAfterS: action.retryAfterS },
      };
    case "turn/interrupted":
      if (!isBusy(state.phase)) {
        return state;
      }
      return {
        ...state,
        phase: "failed",
        activity: null,
        error: {
          code: "STREAM_INTERRUPTED",
          message:
            "The connection closed before the turn finished. Tool results already shown are complete; the answer may be cut short.",
          retryAfterS: null,
        },
      };
    case "turn/stopped":
      return isBusy(state.phase) ? { ...state, phase: "stopped", activity: null } : state;
    case "banner/raised":
      return { ...state, banners: addBanner(state.banners, action.banner) };
    case "banner/dismissed":
      return { ...state, banners: state.banners.filter((banner) => banner.id !== action.id) };
  }
}
