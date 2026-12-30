import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { encodeSse, scriptFor } from "../../mock/illustrative-turns";
import { ApiError, fetchConfig, fetchGraph, parseRetryAfter, readErrorBody, streamChat } from "./client";
import type { ChatRequest, GatewayEvent } from "./types";

const REQUEST: ChatRequest = { prompt: "test", prompt_id: null, session_id: "s-1", force_replay: false };

const encoder = new TextEncoder();

/** Splits the UTF-8 bytes of a stream at fixed offsets, so cuts can land inside a multi-byte character. */
function byteChunks(text: string, size: number): Uint8Array[] {
  const bytes = encoder.encode(text);
  const chunks: Uint8Array[] = [];
  for (let offset = 0; offset < bytes.length; offset += size) {
    chunks.push(bytes.slice(offset, offset + size));
  }
  return chunks;
}

function streamResponse(chunks: readonly (string | Uint8Array)[], failAfter = false): Response {
  let index = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      const chunk = chunks[index];
      index += 1;
      if (chunk !== undefined) {
        controller.enqueue(typeof chunk === "string" ? encoder.encode(chunk) : chunk);
      } else if (failAfter) {
        controller.error(new TypeError("network lost"));
      } else {
        controller.close();
      }
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

function stubFetch(respond: () => Response | Error): ReturnType<typeof vi.fn> {
  const mock = vi.fn(() => {
    const response = respond();
    return response instanceof Error ? Promise.reject(response) : Promise.resolve(response);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

beforeEach(() => {
  vi.stubEnv("BASE_URL", "/portfolio/ask-itu/");
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("parseRetryAfter", () => {
  it("reads delta seconds and HTTP dates", () => {
    expect(parseRetryAfter("20")).toBe(20);
    expect(parseRetryAfter("0.4")).toBe(1);
    expect(parseRetryAfter("Tue, 29 Dec 2026 10:00:30 GMT", Date.parse("2026-12-29T10:00:00Z"))).toBe(30);
    expect(parseRetryAfter("Tue, 29 Dec 2026 09:00:00 GMT", Date.parse("2026-12-29T10:00:00Z"))).toBe(0);
  });

  it("returns null when the header is missing or unreadable", () => {
    expect(parseRetryAfter(null)).toBeNull();
    expect(parseRetryAfter("")).toBeNull();
    expect(parseRetryAfter("soon")).toBeNull();
  });
});

describe("readErrorBody", () => {
  it("reads the error shapes a FastAPI app can send", () => {
    expect(readErrorBody({ error: { code: "RATE_LIMITED", message: "Slow down." } })).toEqual({ code: "RATE_LIMITED", message: "Slow down." });
    expect(readErrorBody({ detail: "Not found" })).toEqual({ code: null, message: "Not found" });
    expect(readErrorBody({ detail: { code: "X", message: "Y" } })).toEqual({ code: "X", message: "Y" });
    expect(readErrorBody({ code: "A", message: "B" })).toEqual({ code: "A", message: "B" });
  });

  it("drops long strings and non-objects so traces are never displayed", () => {
    expect(readErrorBody({ detail: `Traceback ${"x".repeat(400)}` })).toEqual({ code: null, message: null });
    expect(readErrorBody("<html>502</html>")).toEqual({ code: null, message: null });
    expect(readErrorBody(null)).toEqual({ code: null, message: null });
  });
});

describe("getJson helpers", () => {
  it("requests URLs under the base path", async () => {
    const mock = stubFetch(() => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    await fetchConfig();
    await fetchGraph(["ITU-T Y.3100"], 1);
    expect(mock.mock.calls.map((call) => call[0])).toEqual([
      "/portfolio/ask-itu/api/config",
      "/portfolio/ask-itu/api/graph?doc_ids=ITU-T+Y.3100&depth=1",
    ]);
  });

  it("turns an HTTP 429 into an ApiError with the retry time", async () => {
    stubFetch(
      () =>
        new Response(JSON.stringify({ error: { code: "RATE_LIMITED", message: "Rate limit reached." } }), {
          status: 429,
          headers: { "Retry-After": "17" },
        }),
    );
    const error = await fetchConfig().catch((cause: unknown) => cause);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "RATE_LIMITED", status: 429, retryAfterS: 17, message: "Rate limit reached." });
  });

  it("does not show a non-JSON error body", async () => {
    stubFetch(() => new Response("<html><body>Traceback (most recent call last)</body></html>", { status: 502 }));
    const error = (await fetchConfig().catch((cause: unknown) => cause)) as ApiError;
    expect(error.code).toBe("HTTP_502");
    expect(error.message).toBe("The gateway could not reach an upstream service.");
  });

  it("reports a network failure without the underlying exception text", async () => {
    stubFetch(() => new TypeError("fetch failed: ECONNREFUSED 127.0.0.1:8000"));
    const error = (await fetchConfig().catch((cause: unknown) => cause)) as ApiError;
    expect(error.code).toBe("NETWORK_ERROR");
    expect(error.message).not.toContain("ECONNREFUSED");
  });
});

describe("streamChat", () => {
  const collect = async (response: Response): Promise<{ outcome: string; events: GatewayEvent[] }> => {
    stubFetch(() => response);
    const events: GatewayEvent[] = [];
    const outcome = await streamChat(REQUEST, (batch) => events.push(...batch), new AbortController().signal);
    return { outcome, events };
  };

  it("posts JSON to the stream endpoint under the base path", async () => {
    const mock = stubFetch(() => streamResponse(['event: done\ndata: {"seq":0,"t_ms":1}\n\n']));
    await streamChat(REQUEST, () => undefined, new AbortController().signal);
    const [url, init] = mock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/portfolio/ask-itu/api/chat/stream");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual(REQUEST);
  });

  it("delivers every event of a recorded turn in order, even when chunks split events", async () => {
    const script = scriptFor({ prompt: "p", promptId: "sg13-liaisons", replay: null });
    const wire = script.events.map((event, seq) => encodeSse(event, seq, seq * 10)).join("");
    expect(wire).toMatch(/[^\x00-\x7F]/);
    const { outcome, events } = await collect(streamResponse(byteChunks(wire, 97)));
    expect(outcome).toBe("completed");
    expect(events.map((event) => event.type)).toEqual(script.events.map((event) => event.type));
    expect(events.map((event) => event.seq)).toEqual(script.events.map((_, seq) => seq));
  });

  it("reports an interrupted stream when it closes before done", async () => {
    const { outcome, events } = await collect(streamResponse(['event: meta\ndata: {"seq":0,"t_ms":0}\n\n', "event: answer_token\ndata: {"]));
    expect(outcome).toBe("interrupted");
    expect(events.map((event) => event.type)).toEqual(["meta"]);
  });

  it("reports an interrupted stream when the connection breaks while reading", async () => {
    const { outcome, events } = await collect(streamResponse(['event: meta\ndata: {"seq":0,"t_ms":0}\n\n'], true));
    expect(outcome).toBe("interrupted");
    expect(events).toHaveLength(1);
  });

  it("treats an error event as the end of the turn", async () => {
    const { outcome } = await collect(streamResponse(['event: error\ndata: {"seq":0,"t_ms":0,"code":"X","message":"Y"}\n\n']));
    expect(outcome).toBe("completed");
  });

  it("rejects with ApiError and the retry time on HTTP 429", async () => {
    stubFetch(() => new Response(JSON.stringify({ detail: "Too many requests" }), { status: 429, headers: { "Retry-After": "20" } }));
    const error = await streamChat(REQUEST, () => undefined, new AbortController().signal).catch((cause: unknown) => cause);
    expect(error).toMatchObject({ code: "RATE_LIMITED", retryAfterS: 20, message: "Too many requests" });
  });

  it("rejects with the gateway's message and the retry time when every stream slot is taken (HTTP 503)", async () => {
    const body = { error: { code: "SERVER_BUSY", message: "The playground is serving its maximum number of chat streams. Try again in a few seconds.", details: [] } };
    stubFetch(() => new Response(JSON.stringify(body), { status: 503, headers: { "Retry-After": "5", "Content-Type": "application/json" } }));
    const error = await streamChat(REQUEST, () => undefined, new AbortController().signal).catch((cause: unknown) => cause);
    expect(error).toMatchObject({ code: "SERVER_BUSY", status: 503, retryAfterS: 5, message: body.error.message });
  });

  it("gives a plain message for a 503 that the server wrote itself, without a JSON body", async () => {
    stubFetch(() => new Response("Service Unavailable", { status: 503, headers: { "Content-Type": "text/plain" } }));
    const error = await streamChat(REQUEST, () => undefined, new AbortController().signal).catch((cause: unknown) => cause);
    expect(error).toMatchObject({ code: "HTTP_503", status: 503, retryAfterS: null, message: "The service is temporarily unavailable." });
  });

  it("rethrows an abort so the caller can tell Stop from a failure", async () => {
    stubFetch(() => new DOMException("aborted", "AbortError"));
    const error = await streamChat(REQUEST, () => undefined, new AbortController().signal).catch((cause: unknown) => cause);
    expect(error).toBeInstanceOf(DOMException);
    expect((error as DOMException).name).toBe("AbortError");
  });
});
