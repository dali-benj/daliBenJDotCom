/**
 * Read-only JSON viewer with light token colouring for arguments, schemas and raw envelopes (REQ-US-003).
 * Output is built from text nodes; the JSON is never parsed as markup.
 */

import type { JSX } from "preact";

type TokenKind = "key" | "string" | "number" | "literal" | "punct";

interface Token {
  kind: TokenKind;
  text: string;
}

const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b/g;

/** Splits pretty-printed JSON into coloured tokens; text between matches is punctuation and whitespace. */
export function tokenizeJson(json: string): Token[] {
  const tokens: Token[] = [];
  let cursor = 0;
  for (const match of json.matchAll(TOKEN)) {
    const index = match.index;
    if (index > cursor) {
      tokens.push({ kind: "punct", text: json.slice(cursor, index) });
    }
    if (match[1] !== undefined) {
      tokens.push({ kind: match[2] !== undefined ? "key" : "string", text: match[1] });
      if (match[2] !== undefined) {
        tokens.push({ kind: "punct", text: match[2] });
      }
    } else if (match[3] !== undefined) {
      tokens.push({ kind: "number", text: match[3] });
    } else {
      tokens.push({ kind: "literal", text: match[0] });
    }
    cursor = index + match[0].length;
  }
  if (cursor < json.length) {
    tokens.push({ kind: "punct", text: json.slice(cursor) });
  }
  return tokens;
}

export function prettyJson(value: unknown): string {
  return JSON.stringify(value, null, 2) ?? "null";
}

interface JsonViewProps {
  value: unknown;
  label: string;
  maxHeight?: number;
}

export function JsonView({ value, label, maxHeight }: JsonViewProps): JSX.Element {
  const tokens = tokenizeJson(prettyJson(value));
  return (
    <pre
      class="json"
      tabIndex={0}
      role="group"
      aria-label={label}
      style={maxHeight ? { maxHeight: `${maxHeight}px` } : undefined}
    >
      <code>
        {tokens.map((token, index) =>
          token.kind === "punct" ? (
            token.text
          ) : (
            <span key={index} class={`json__${token.kind}`}>
              {token.text}
            </span>
          ),
        )}
      </code>
    </pre>
  );
}
