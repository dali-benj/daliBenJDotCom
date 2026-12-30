/**
 * Incremental Server-Sent Events parser for the POST api/chat/stream body (REQ-FN-402).
 * EventSource cannot send a POST body, so the stream is read with fetch and parsed here.
 * Follows the WHATWG event-stream rules: LF, CRLF or CR line ends, multi-line data, comments.
 */

import { GATEWAY_EVENT_TYPES, type GatewayEvent, type GatewayEventType } from "./types";

export interface RawSseEvent {
  event: string;
  data: string;
}

export interface SseParser {
  /** Feeds one decoded chunk. A chunk may end anywhere, including inside a line or between CR and LF. */
  feed(chunk: string): void;
  /** Call when the stream ends. An event without its closing blank line is discarded, as the standard requires. */
  end(): void;
}

export function createSseParser(onEvent: (event: RawSseEvent) => void): SseParser {
  let buffer = "";
  let eventName = "";
  let dataLines: string[] = [];
  let skipLeadingLf = false;

  const dispatch = (): void => {
    if (dataLines.length > 0) {
      onEvent({ event: eventName === "" ? "message" : eventName, data: dataLines.join("\n") });
    }
    eventName = "";
    dataLines = [];
  };

  const handleLine = (line: string): void => {
    if (line === "") {
      dispatch();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  };

  return {
    feed(chunk: string): void {
      let text = buffer + chunk;
      if (skipLeadingLf && text.length > 0) {
        if (text.startsWith("\n")) {
          text = text.slice(1);
        }
        skipLeadingLf = false;
      }
      let start = 0;
      for (let i = 0; i < text.length; i += 1) {
        const char = text[i];
        if (char !== "\n" && char !== "\r") {
          continue;
        }
        handleLine(text.slice(start, i));
        if (char === "\r") {
          if (i + 1 < text.length) {
            if (text[i + 1] === "\n") {
              i += 1;
            }
          } else {
            // The LF of a CRLF pair may arrive at the start of the next chunk.
            skipLeadingLf = true;
          }
        }
        start = i + 1;
      }
      buffer = text.slice(start);
    },
    end(): void {
      buffer = "";
      eventName = "";
      dataLines = [];
      skipLeadingLf = false;
    },
  };
}

function isGatewayEventType(name: string): name is GatewayEventType {
  return (GATEWAY_EVENT_TYPES as readonly string[]).includes(name);
}

/**
 * Turns a raw SSE event into a typed gateway event.
 * Returns null for unknown event types and for data that is not a JSON object,
 * so a newer backend or a corrupt frame cannot break the view.
 */
export function toGatewayEvent(raw: RawSseEvent): GatewayEvent | null {
  if (!isGatewayEventType(raw.event)) {
    return null;
  }
  let payload: unknown;
  try {
    payload = JSON.parse(raw.data);
  } catch {
    return null;
  }
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    return null;
  }
  return { ...(payload as object), type: raw.event } as GatewayEvent;
}
