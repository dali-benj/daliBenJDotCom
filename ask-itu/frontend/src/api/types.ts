/**
 * Types of the WEB API CONTRACT shared with the FastAPI web app (SAD VC-04.1, REQ-FN-402).
 * The backend is the source of truth; these mirror the JSON it sends.
 */

export type Suite = "A" | "B" | "C";
export type Mode = "LIVE" | "CACHED_REPLAY";
export type CacheStatus = "LIVE" | "CACHE_HIT" | "LOCAL_CORPUS" | "STALE_FALLBACK";
export type VerificationStatus = "VERIFIED_EXACT" | "PARTIAL_MATCH" | "NOT_FOUND";
export type LlmUnavailableReason = "NO_API_KEY" | "DAILY_BUDGET_EXHAUSTED" | "PROVIDER_UNREACHABLE";
export type ReplayReason = LlmUnavailableReason | "REQUESTED";

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };

// --- Governance & Provenance Envelope (REQ-FN-001) ---------------------------------------

export interface Provenance {
  source_system: string;
  document_or_endpoint: string;
  edition_or_fetched_utc: string;
  exact_anchors: string[];
  cache_status: CacheStatus;
  verification_status: VerificationStatus;
}

export interface ErrorBlock {
  code: string;
  message: string;
  details?: JsonObject[];
  hint?: string | null;
}

export interface Envelope {
  data: JsonObject | null;
  truncated: boolean;
  total_available: number | null;
  provenance: Provenance;
  notices: string[];
  error: ErrorBlock | null;
}

// --- GET api/config ------------------------------------------------------------------------

export interface HeroPrompt {
  id: string;
  title: string;
  subtitle: string;
  prompt: string;
  suites: Suite[];
  is_hero: boolean;
  replay_available: boolean;
}

export interface CorpusInfo {
  rr_edition: string;
  rr_slice: { start_mhz: number; end_mhz: number };
  rr_footnotes: number;
  recommendations: number;
  status_checked_utc: string;
  built_utc: string;
}

export interface AppConfig {
  app: { name: string; version: string; public_base_url: string; public_mcp_url: string };
  llm: { available: boolean; model: string | null; reason: LlmUnavailableReason | null };
  hero_prompts: HeroPrompt[];
  corpus: CorpusInfo | null;
  limits: {
    chat_turns_per_minute: number;
    mcp_requests_per_minute: number;
    max_prompt_chars: number;
    max_payload_bytes: number;
  };
  disclaimer: string;
}

// --- GET api/tools -------------------------------------------------------------------------

export interface ToolInfo {
  name: string;
  title: string | null;
  description: string;
  suite: Suite;
  input_schema: JsonObject;
  annotations: { readOnlyHint: boolean; destructiveHint: boolean; idempotentHint: boolean };
}

export interface ToolCatalog {
  server: { name: string; version: string };
  protocol_version: string;
  tools: ToolInfo[];
}

// --- Graph JSON (data of get_conflict_subgraph) ----------------------------------------------

export type NodeStatus = "In Force" | "Superseded" | "Withdrawn" | "External" | "Unknown";
export type ConflictKind = "SUPERSEDED_REFERENCE" | "VERSION_DRIFT" | "UNRESOLVED_REFERENCE";
export type Severity = "critical" | "warning" | "info" | "none";

export interface GraphNode {
  id: string;
  label: string;
  sector: "ITU-T" | "ITU-R" | "ITU-D" | "External";
  kind: "recommendation" | "report" | "external";
  title: string;
  status: NodeStatus;
  edition: string | null;
  ingested: boolean;
  is_seed: boolean;
  source_url: string | null;
  conflict_count: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  ref_type: "Normative" | "Informative";
  cited_edition: string | null;
  cited_edition_status: "In Force" | "Superseded" | "Withdrawn" | "Ambiguous" | "Unmatched" | null;
  conflict: ConflictKind | null;
  severity: Severity;
  source_section: string | null;
  source_page: string | null;
  excerpt: string | null;
  anchor: string;
}

export interface GraphSummary {
  nodes: number;
  edges: number;
  superseded_references: number;
  version_drifts: number;
  unresolved_references: number;
  omitted_nodes: number;
  omitted_edges: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  seed_doc_ids: string[];
  depth: number;
  summary: GraphSummary;
}

export interface GraphResponse {
  graph: GraphData;
  envelope: Envelope;
}

// --- SSE events of POST api/chat/stream (REQ-FN-402) -----------------------------------------

interface EventBase {
  seq: number;
  t_ms: number;
}

export interface ReplayInfo {
  captured_at_utc: string;
  synthesis: "llm" | "scripted";
  reason: ReplayReason;
}

export type StatusSource =
  | "LLM"
  | "ITU_DATAHUB_V2"
  | "WB_DATA360_ITU_DH"
  | "IETF_DATATRACKER_V1"
  | "MCP"
  | "GATEWAY";

export interface MetaEvent extends EventBase {
  type: "meta";
  turn_id: string;
  mode: Mode;
  model: string | null;
  prompt: string;
  prompt_id: string | null;
  replay: ReplayInfo | null;
}

export interface StatusEvent extends EventBase {
  type: "status";
  level: "info" | "warning" | "error";
  source: StatusSource;
  code: string;
  message: string;
}

export interface ToolStartEvent extends EventBase {
  type: "tool_start";
  call_id: string;
  tool: string;
  suite: Suite;
  arguments: JsonObject;
  initiated_by: "llm" | "orchestrator" | "script";
}

export interface ToolResultEvent extends EventBase {
  type: "tool_result";
  call_id: string;
  tool: string;
  suite: Suite;
  latency_ms: number;
  is_error: boolean;
  cache_status: string | null;
  verification_status: string | null;
  truncated: boolean;
  envelope_bytes: number;
  envelope: Envelope;
}

export interface GraphUpdateEvent extends EventBase {
  type: "graph_update";
  call_id: string;
  graph: GraphData;
}

export interface AnswerTokenEvent extends EventBase {
  type: "answer_token";
  text: string;
}

export interface CitationAnchor {
  anchor: string;
  call_id: string;
  tool: string;
  source_url: string | null;
}

export interface CitationsEvent extends EventBase {
  type: "citations";
  validated: boolean;
  anchors: CitationAnchor[];
  unanchored: string[];
  removed: string[];
}

export interface ErrorEvent extends EventBase {
  type: "error";
  code: string;
  message: string;
}

export interface DoneEvent extends EventBase {
  type: "done";
  turn_id: string;
  mode: Mode;
  tool_calls: number;
  total_ms: number;
  usage: { input_tokens: number; output_tokens: number } | null;
}

export type GatewayEvent =
  | MetaEvent
  | StatusEvent
  | ToolStartEvent
  | ToolResultEvent
  | GraphUpdateEvent
  | AnswerTokenEvent
  | CitationsEvent
  | ErrorEvent
  | DoneEvent;

export type GatewayEventType = GatewayEvent["type"];

export const GATEWAY_EVENT_TYPES: readonly GatewayEventType[] = [
  "meta",
  "status",
  "tool_start",
  "tool_result",
  "graph_update",
  "answer_token",
  "citations",
  "error",
  "done",
];

export interface ChatRequest {
  prompt: string;
  prompt_id: string | null;
  session_id: string;
  force_replay: boolean;
}

// --- GET health ----------------------------------------------------------------------------

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  mcp: JsonObject;
  llm: JsonObject;
}
