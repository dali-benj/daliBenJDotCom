import { describe, expect, it } from "vitest";

import { encodeSse, scriptFor, type ScriptedTurn } from "../../mock/illustrative-turns";
import { createSseParser, toGatewayEvent } from "../api/sse";
import type { Envelope, GatewayEvent, ToolResultEvent } from "../api/types";
import { initialTurnState, isBusy, turnReducer, type TurnState } from "./reducer";

/** Sends a recorded turn through the same path as the browser: SSE text -> parser -> typed events. */
function eventsOf(turn: ScriptedTurn): GatewayEvent[] {
  const events: GatewayEvent[] = [];
  const parser = createSseParser((raw) => {
    const event = toGatewayEvent(raw);
    if (event) {
      events.push(event);
    }
  });
  turn.events.forEach((event, seq) => parser.feed(encodeSse(event, seq, seq)));
  parser.end();
  return events;
}

function started(prompt = "question", promptId: string | null = null): TurnState {
  return turnReducer(initialTurnState, { type: "turn/started", prompt, promptId });
}

function play(turn: ScriptedTurn, from: TurnState = started()): TurnState {
  return turnReducer(from, { type: "turn/events", events: eventsOf(turn) });
}

const envelope = (overrides: Partial<Envelope> = {}): Envelope => ({
  data: {},
  truncated: false,
  total_available: null,
  provenance: {
    source_system: "ITU_RR_2024",
    document_or_endpoint: "Article 5",
    edition_or_fetched_utc: "Edition of 2024",
    exact_anchors: ["RR 5.430A"],
    cache_status: "LOCAL_CORPUS",
    verification_status: "VERIFIED_EXACT",
  },
  notices: [],
  error: null,
  ...overrides,
});

const toolResult = (overrides: Partial<ToolResultEvent> = {}): ToolResultEvent => ({
  type: "tool_result",
  seq: 2,
  t_ms: 20,
  call_id: "c1",
  tool: "resolve_rr_footnote",
  suite: "B",
  latency_ms: 6,
  is_error: false,
  cache_status: "LOCAL_CORPUS",
  verification_status: "VERIFIED_EXACT",
  truncated: false,
  envelope_bytes: 300,
  envelope: envelope(),
  ...overrides,
});

describe("turnReducer: lifecycle", () => {
  it("starts in the connecting phase with a clean turn", () => {
    const state = started("What is 5.430A?", "rr-5430a");
    expect(state).toMatchObject({ phase: "connecting", prompt: "What is 5.430A?", promptId: "rr-5430a", toolCalls: [], answer: "" });
    expect(isBusy(state.phase)).toBe(true);
  });

  it("is pure: it never mutates the previous state", () => {
    const before = started();
    const frozen = JSON.stringify(before);
    play(scriptFor({ prompt: "p", promptId: "hero-5g-midband", replay: null }), before);
    expect(JSON.stringify(before)).toBe(frozen);
  });

  it("starts each question without the reference check of the one before", () => {
    const state = play(scriptFor({ prompt: "p", promptId: "hero-5g-midband", replay: null }));
    expect(state.graph).not.toBeNull();
    const next = turnReducer(state, { type: "turn/started", prompt: "next", promptId: null });
    expect(next.graph).toBeNull();
    expect(next.graphCallId).toBeNull();
  });
});

describe("turnReducer: recorded hero turn", () => {
  const state = play(scriptFor({ prompt: "Compare Kenya and Morocco", promptId: "hero-5g-midband", replay: null }));

  it("finishes in LIVE mode with the summary from the done event", () => {
    expect(state.phase).toBe("done");
    expect(state.mode).toBe("LIVE");
    expect(state.model).toBe("mock-llm-1");
    expect(state.replay).toBeNull();
    expect(state.summary).toEqual({ toolCalls: 7, totalMs: 12840, usage: { input_tokens: 5120, output_tokens: 412 } });
    expect(state.error).toBeNull();
    expect(state.activity).toBeNull();
  });

  it("records one card per tool call, in call order, each with its result", () => {
    expect(state.toolCalls.map((call) => call.tool)).toEqual([
      "compare_countries_connectivity",
      "search_itu_liaison_statements",
      "lookup_rr_article_allocation",
      "resolve_rr_footnote",
      "lookup_rr_article_allocation",
      "detect_standard_conflicts",
      "get_conflict_subgraph",
    ]);
    expect(state.toolCalls.every((call) => call.result !== null)).toBe(true);
    expect(state.toolCalls.map((call) => call.suite).join("")).toBe("AABBBCC");
    expect(state.toolCalls[0]?.arguments).toEqual({ countries: ["Kenya", "Morocco"], indicator_codes: ["IT_NET_USER", "MOB_COV_5G"] });
    expect(state.toolCalls[0]?.initiatedBy).toBe("llm");
  });

  it("exposes cache status, verification status and truncation of each result", () => {
    const byId = new Map(state.toolCalls.map((call) => [call.callId, call.result]));
    expect(byId.get("call-2")).toMatchObject({ cacheStatus: "STALE_FALLBACK", latencyMs: 10184 });
    expect(byId.get("call-5")).toMatchObject({ verificationStatus: "NOT_FOUND", cacheStatus: "LOCAL_CORPUS", isError: false });
    expect(byId.get("call-6")).toMatchObject({ truncated: true });
    expect(byId.get("call-6")?.envelope.total_available).toBe(14);
    expect(byId.get("call-7")?.envelopeBytes).toBeGreaterThan(1000);
  });

  it("raises one banner per degraded source and names the source", () => {
    expect(state.banners.map((banner) => banner.id)).toEqual(["ITU_DATAHUB_V2:UPSTREAM_FORBIDDEN", "IETF_DATATRACKER_V1:STALE_FALLBACK"]);
    expect(state.banners.every((banner) => banner.level === "warning")).toBe(true);
  });

  it("stores the graph of the graph_update event with the call that produced it", () => {
    expect(state.graphCallId).toBe("call-7");
    expect(state.graph?.seed_doc_ids).toEqual(["ITU-T Y.3100", "ITU-T Y.3102", "ITU-R M.2012", "ITU-R M.2101"]);
    expect(state.graph?.summary.omitted_nodes).toBe(6);
  });

  it("concatenates answer tokens and keeps the citation check", () => {
    expect(state.answer).toContain("| Individuals using the Internet | 34.98 % [[IT_NET_USER:KEN:2024]]");
    expect(state.answer.endsWith("[[ITU-T Y.3100]].\n")).toBe(true);
    expect(state.citations?.validated).toBe(false);
    expect(state.citations?.unanchored).toEqual(["RR 5.433A"]);
    expect(state.citations?.anchors.find((entry) => entry.anchor === "RR 5.430A")).toMatchObject({ call_id: "call-3" });
  });

  it("gives the same final state when events arrive one at a time", () => {
    const events = eventsOf(scriptFor({ prompt: "Compare Kenya and Morocco", promptId: "hero-5g-midband", replay: null }));
    const stepped = events.reduce((current, event) => turnReducer(current, { type: "turn/events", events: [event] }), started());
    expect(stepped).toEqual(state);
  });
});

describe("turnReducer: cached replay", () => {
  const state = play(scriptFor({ prompt: "p", promptId: "hero-5g-midband", replay: "DAILY_BUDGET_EXHAUSTED" }));

  it("marks the turn as a replay with its capture time and reason", () => {
    expect(state.mode).toBe("CACHED_REPLAY");
    expect(state.model).toBeNull();
    expect(state.replay).toEqual({ captured_at_utc: "2026-12-28T16:40:00Z", synthesis: "llm", reason: "DAILY_BUDGET_EXHAUSTED" });
    expect(state.summary?.usage).toBeNull();
    expect(state.toolCalls.every((call) => call.initiatedBy === "script")).toBe(true);
    expect(state.banners.some((banner) => banner.source === "LLM")).toBe(true);
  });
});

describe("turnReducer: events", () => {
  it("shows info status as the activity line and clears it when the answer starts", () => {
    let state = turnReducer(started(), {
      type: "turn/events",
      events: [{ type: "status", seq: 0, t_ms: 0, level: "info", source: "LLM", code: "PLANNING", message: "Choosing tools." }],
    });
    expect(state.activity).toBe("Choosing tools.");
    expect(state.banners).toEqual([]);
    state = turnReducer(state, { type: "turn/events", events: [{ type: "answer_token", seq: 1, t_ms: 5, text: "Kenya" }] });
    expect(state.activity).toBeNull();
    expect(state.answer).toBe("Kenya");
  });

  it("does not duplicate a banner for the same source and code", () => {
    const warning: GatewayEvent = { type: "status", seq: 0, t_ms: 0, level: "warning", source: "MCP", code: "SLOW", message: "Slow." };
    const state = turnReducer(started(), { type: "turn/events", events: [warning, { ...warning, seq: 1 }] });
    expect(state.banners).toHaveLength(1);
  });

  it("derives a stale-data banner from a tool result when the backend sent no status event", () => {
    const stale = toolResult({
      cache_status: "STALE_FALLBACK",
      envelope: envelope({ provenance: { ...envelope().provenance, source_system: "WB_DATA360_ITU_DH", cache_status: "STALE_FALLBACK" } }),
    });
    const state = turnReducer(started(), { type: "turn/events", events: [stale] });
    expect(state.banners).toEqual([expect.objectContaining({ id: "WB_DATA360_ITU_DH:STALE_FALLBACK", level: "warning", source: "WB_DATA360_ITU_DH" })]);
  });

  it("derives an unavailable-source banner from a failed tool result and keeps the error block", () => {
    const state = play(scriptFor({ prompt: "p", promptId: "sg13-liaisons", replay: null }));
    const failed = state.toolCalls.find((call) => call.tool === "get_indicator_methodology");
    expect(failed?.result).toMatchObject({ isError: true, verificationStatus: "NOT_FOUND" });
    expect(failed?.result?.envelope.error?.code).toBe("UPSTREAM_UNAVAILABLE");
    expect(state.banners.map((banner) => banner.id)).toContain("ITU_DATAHUB_V2:UPSTREAM_UNAVAILABLE");
    expect(state.phase).toBe("done");
  });

  it("keeps a tool call running until its result arrives, and attaches the result to the right call", () => {
    const start = (id: string): GatewayEvent => ({
      type: "tool_start", seq: 0, t_ms: 0, call_id: id, tool: "resolve_rr_footnote", suite: "B", arguments: { footnote_ids: ["5.430A"] }, initiated_by: "llm",
    });
    let state = turnReducer(started(), { type: "turn/events", events: [start("c1"), start("c2")] });
    expect(state.toolCalls.map((call) => call.result)).toEqual([null, null]);
    state = turnReducer(state, { type: "turn/events", events: [toolResult({ call_id: "c2" })] });
    expect(state.toolCalls.map((call) => call.result !== null)).toEqual([false, true]);
  });

  it("ignores a repeated tool_start and accepts a result whose start was never seen", () => {
    const start: GatewayEvent = {
      type: "tool_start", seq: 0, t_ms: 0, call_id: "c1", tool: "resolve_rr_footnote", suite: "B", arguments: {}, initiated_by: "llm",
    };
    const state = turnReducer(started(), { type: "turn/events", events: [start, start, toolResult({ call_id: "c9" })] });
    expect(state.toolCalls.map((call) => call.callId)).toEqual(["c1", "c9"]);
  });

  it("falls back to the provenance when the event carries no status fields, and drops unknown values", () => {
    const state = turnReducer(started(), {
      type: "turn/events",
      events: [toolResult({ cache_status: null, verification_status: "SOMETHING_NEW" })],
    });
    expect(state.toolCalls[0]?.result).toMatchObject({ cacheStatus: "LOCAL_CORPUS", verificationStatus: null });
  });
});

describe("turnReducer: failures", () => {
  it("fails on an error event and stays failed when done follows", () => {
    const state = play(scriptFor({ prompt: "mock:error", promptId: null, replay: null }));
    expect(state.phase).toBe("failed");
    expect(state.error).toEqual({ code: "LLM_PROVIDER_ERROR", message: expect.stringContaining("LLM provider"), retryAfterS: null });
    expect(state.answer).toContain("[[RR 5.430A]]");
    expect(state.toolCalls).toHaveLength(1);
    expect(state.banners.map((banner) => banner.level)).toEqual(["error"]);
  });

  it("reports a dropped connection and keeps what was received", () => {
    const dropped = play(scriptFor({ prompt: "mock:drop", promptId: null, replay: null }));
    expect(dropped.phase).toBe("streaming");
    const state = turnReducer(dropped, { type: "turn/interrupted" });
    expect(state.phase).toBe("failed");
    expect(state.error?.code).toBe("STREAM_INTERRUPTED");
    expect(state.toolCalls).toHaveLength(1);
    expect(state.answer.length).toBeGreaterThan(0);
  });

  it("stores an HTTP failure with its retry time", () => {
    const state = turnReducer(started(), { type: "turn/failed", code: "RATE_LIMITED", message: "Rate limit reached.", retryAfterS: 20 });
    expect(state).toMatchObject({ phase: "failed", error: { code: "RATE_LIMITED", retryAfterS: 20 } });
  });

  it("stops on request and drops events that arrive afterwards", () => {
    const stopped = turnReducer(started(), { type: "turn/stopped" });
    expect(stopped.phase).toBe("stopped");
    const late = turnReducer(stopped, { type: "turn/events", events: [{ type: "answer_token", seq: 9, t_ms: 9, text: "late" }] });
    expect(late).toBe(stopped);
    expect(turnReducer(stopped, { type: "turn/interrupted" })).toBe(stopped);
  });

  it("does not turn a finished turn into a stopped or interrupted one", () => {
    const done = play(scriptFor({ prompt: "p", promptId: "rr-5430a", replay: null }));
    expect(turnReducer(done, { type: "turn/stopped" })).toBe(done);
    expect(turnReducer(done, { type: "turn/interrupted" })).toBe(done);
  });
});

describe("turnReducer: banners", () => {
  it("raises and dismisses banners by id", () => {
    const banner = { id: "MCP:GRAPH_UNAVAILABLE", level: "warning" as const, source: "MCP", code: "GRAPH_UNAVAILABLE", message: "No graph." };
    const raised = turnReducer(initialTurnState, { type: "banner/raised", banner });
    expect(raised.banners).toEqual([banner]);
    expect(turnReducer(raised, { type: "banner/raised", banner }).banners).toHaveLength(1);
    expect(turnReducer(raised, { type: "banner/dismissed", id: banner.id }).banners).toEqual([]);
  });
});
