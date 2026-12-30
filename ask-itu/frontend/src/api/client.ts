/**
 * HTTP client for the web app API (REQ-UI-006, REQ-CM-001).
 * Failures become ApiError values with a readable message; raw upstream bodies and
 * stack traces never reach the view.
 */

import { createSseParser, toGatewayEvent } from "./sse";
import type { AppConfig, ChatRequest, GatewayEvent, GraphResponse, ToolCatalog } from "./types";
import { apiUrl } from "./urls";

export class ApiError extends Error {
  readonly code: string;
  readonly status: number | null;
  readonly retryAfterS: number | null;

  constructor(code: string, message: string, status: number | null = null, retryAfterS: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.retryAfterS = retryAfterS;
  }
}

/** Parses Retry-After as delta seconds or as an HTTP date. Returns whole seconds, or null. */
export function parseRetryAfter(header: string | null, nowMs: number = Date.now()): number | null {
  if (header === null || header.trim() === "") {
    return null;
  }
  const seconds = Number(header);
  if (Number.isFinite(seconds)) {
    return Math.max(0, Math.ceil(seconds));
  }
  const dateMs = Date.parse(header);
  return Number.isNaN(dateMs) ? null : Math.max(0, Math.ceil((dateMs - nowMs) / 1000));
}

const STATUS_MESSAGES: Readonly<Record<number, string>> = {
  400: "The request was not accepted.",
  413: "The prompt is too long.",
  422: "The request was not accepted.",
  429: "Rate limit reached.",
  502: "The gateway could not reach an upstream service.",
  503: "The service is temporarily unavailable.",
  504: "The gateway timed out waiting for an upstream service.",
};

interface ErrorFields {
  code: string | null;
  message: string | null;
}

/** Accepts the error body shapes a FastAPI app can produce and keeps only short plain strings. */
export function readErrorBody(body: unknown): ErrorFields {
  const pick = (value: unknown): string | null =>
    typeof value === "string" && value.length > 0 && value.length <= 300 ? value : null;
  if (typeof body !== "object" || body === null) {
    return { code: null, message: null };
  }
  const record = body as Record<string, unknown>;
  const nested = typeof record.error === "object" && record.error !== null ? (record.error as Record<string, unknown>) : null;
  const detail = typeof record.detail === "object" && record.detail !== null ? (record.detail as Record<string, unknown>) : null;
  return {
    code: pick(nested?.code) ?? pick(detail?.code) ?? pick(record.code),
    message: pick(nested?.message) ?? pick(detail?.message) ?? pick(record.message) ?? pick(record.detail),
  };
}

async function toApiError(response: Response): Promise<ApiError> {
  let fields: ErrorFields = { code: null, message: null };
  try {
    fields = readErrorBody(await response.json());
  } catch {
    // A non-JSON error body (proxy page, plain text) is not shown to the user.
  }
  const retryAfterS = parseRetryAfter(response.headers.get("Retry-After"));
  const fallback = STATUS_MESSAGES[response.status] ?? `The server answered with HTTP ${response.status}.`;
  const code = fields.code ?? (response.status === 429 ? "RATE_LIMITED" : `HTTP_${response.status}`);
  return new ApiError(code, fields.message ?? fallback, response.status, retryAfterS);
}

function networkError(): ApiError {
  return new ApiError("NETWORK_ERROR", "The gateway could not be reached. Check the connection and retry.");
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { headers: { Accept: "application/json" }, signal: signal ?? null });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") {
      throw cause;
    }
    throw networkError();
  }
  if (!response.ok) {
    throw await toApiError(response);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("BAD_RESPONSE", "The gateway sent a response that could not be read.", response.status);
  }
}

export function fetchConfig(signal?: AbortSignal): Promise<AppConfig> {
  return getJson<AppConfig>(apiUrl("config"), signal);
}

export function fetchTools(signal?: AbortSignal): Promise<ToolCatalog> {
  return getJson<ToolCatalog>(apiUrl("tools"), signal);
}

export function fetchGraph(docIds: readonly string[] = [], depth = 1, signal?: AbortSignal): Promise<GraphResponse> {
  const params = docIds.length > 0 ? { doc_ids: docIds.join(","), depth } : { depth };
  return getJson<GraphResponse>(apiUrl("graph", params), signal);
}

export type StreamOutcome = "completed" | "interrupted";

/**
 * Sends one chat turn and calls onEvents with each batch of events read from the stream.
 * Resolves "completed" after a done or error event, "interrupted" if the stream closed first.
 * Rejects with ApiError for HTTP and network failures and with AbortError when aborted.
 */
export async function streamChat(
  request: ChatRequest,
  onEvents: (events: GatewayEvent[]) => void,
  signal: AbortSignal,
): Promise<StreamOutcome> {
  let response: Response;
  try {
    response = await fetch(apiUrl("chat/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") {
      throw cause;
    }
    throw networkError();
  }
  if (!response.ok) {
    throw await toApiError(response);
  }
  if (response.body === null) {
    throw new ApiError("BAD_RESPONSE", "The gateway sent an empty stream.", response.status);
  }

  let finished = false;
  let batch: GatewayEvent[] = [];
  const parser = createSseParser((raw) => {
    const event = toGatewayEvent(raw);
    if (event !== null) {
      batch.push(event);
      finished ||= event.type === "done" || event.type === "error";
    }
  });
  const flush = (): void => {
    if (batch.length > 0) {
      onEvents(batch);
      batch = [];
    }
  };

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      parser.feed(decoder.decode(value, { stream: true }));
      flush();
    }
    parser.feed(decoder.decode());
    parser.end();
    flush();
  } catch (cause) {
    flush();
    if (cause instanceof DOMException && cause.name === "AbortError") {
      throw cause;
    }
    return finished ? "completed" : "interrupted";
  }
  return finished ? "completed" : "interrupted";
}
