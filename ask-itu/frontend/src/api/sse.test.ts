import { describe, expect, it } from "vitest";

import { createSseParser, type RawSseEvent, toGatewayEvent } from "./sse";

function parseChunks(chunks: readonly string[]): RawSseEvent[] {
  const events: RawSseEvent[] = [];
  const parser = createSseParser((event) => events.push(event));
  for (const chunk of chunks) {
    parser.feed(chunk);
  }
  parser.end();
  return events;
}

describe("createSseParser", () => {
  it("parses one complete event", () => {
    expect(parseChunks(['event: meta\ndata: {"seq":0}\n\n'])).toEqual([{ event: "meta", data: '{"seq":0}' }]);
  });

  it("gives the same result however the stream is split into chunks", () => {
    const stream = 'event: tool_start\ndata: {"call_id":"c1"}\n\nevent: answer_token\ndata: {"text":"Kenya: 34.98 %"}\n\n';
    const whole = parseChunks([stream]);
    expect(whole).toHaveLength(2);
    for (let cut = 1; cut < stream.length; cut += 1) {
      expect(parseChunks([stream.slice(0, cut), stream.slice(cut)])).toEqual(whole);
    }
    expect(parseChunks(stream.split(""))).toEqual(whole);
  });

  it("joins multi-line data with a newline", () => {
    expect(parseChunks(["event: answer_token\ndata: line one\ndata: line two\n\n"])).toEqual([
      { event: "answer_token", data: "line one\nline two" },
    ]);
  });

  it("accepts CRLF and bare CR line ends", () => {
    expect(parseChunks(['event: done\r\ndata: {"a":1}\r\n\r\n'])).toEqual([{ event: "done", data: '{"a":1}' }]);
    expect(parseChunks(['event: done\rdata: {"a":1}\r\r'])).toEqual([{ event: "done", data: '{"a":1}' }]);
  });

  it("handles a CRLF pair split across two chunks without inventing an empty event", () => {
    const events = parseChunks(["event: status\r", '\ndata: {"a":1}\r', "\n\r", "\nevent: done\r\ndata: {}\r\n\r\n"]);
    expect(events).toEqual([
      { event: "status", data: '{"a":1}' },
      { event: "done", data: "{}" },
    ]);
  });

  it("ignores comments, unknown fields and id or retry lines", () => {
    const events = parseChunks([": keep-alive\n\nid: 7\nretry: 1000\nfoo: bar\nevent: status\ndata: {}\n\n"]);
    expect(events).toEqual([{ event: "status", data: "{}" }]);
  });

  it("strips exactly one leading space of a value and keeps data without a space", () => {
    expect(parseChunks(["data:  two spaces\n\n", "data:none\n\n"])).toEqual([
      { event: "message", data: " two spaces" },
      { event: "message", data: "none" },
    ]);
  });

  it("does not dispatch an event with no data, and resets the event name after it", () => {
    expect(parseChunks(["event: orphan\n\ndata: x\n\n"])).toEqual([{ event: "message", data: "x" }]);
  });

  it("drops an event that was cut off before its blank line", () => {
    expect(parseChunks(['event: done\ndata: {"a":1}\n'])).toEqual([]);
  });

  it("keeps multi-byte text intact when it is fed as decoded strings", () => {
    expect(parseChunks(['event: answer_token\ndata: {"text":"C\u00F4te d\u2019Ivoire \u00A7 5.430A"}\n\n'])).toEqual([
      { event: "answer_token", data: '{"text":"C\u00F4te d\u2019Ivoire \u00A7 5.430A"}' },
    ]);
  });
});

describe("toGatewayEvent", () => {
  it("adds the event type to the JSON payload", () => {
    expect(toGatewayEvent({ event: "answer_token", data: '{"seq":4,"t_ms":120,"text":"hi"}' })).toEqual({
      type: "answer_token",
      seq: 4,
      t_ms: 120,
      text: "hi",
    });
  });

  it("lets the SSE event name win over a type field inside the payload", () => {
    expect(toGatewayEvent({ event: "done", data: '{"type":"error","seq":1}' })).toMatchObject({ type: "done" });
  });

  it("returns null for unknown event types, bad JSON and non-object payloads", () => {
    expect(toGatewayEvent({ event: "message", data: "{}" })).toBeNull();
    expect(toGatewayEvent({ event: "heartbeat", data: "{}" })).toBeNull();
    expect(toGatewayEvent({ event: "meta", data: "{not json" })).toBeNull();
    expect(toGatewayEvent({ event: "meta", data: "[1,2]" })).toBeNull();
    expect(toGatewayEvent({ event: "meta", data: "null" })).toBeNull();
  });
});
