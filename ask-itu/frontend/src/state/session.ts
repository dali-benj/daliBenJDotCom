/**
 * Per-tab session identifier sent with each chat turn. Held in memory only:
 * the site sets no cookies and writes nothing to browser storage (REQ-US-001: no login, no stored identity).
 */

function randomHex(bytes: number): string {
  const buffer = new Uint8Array(bytes);
  crypto.getRandomValues(buffer);
  return Array.from(buffer, (value) => value.toString(16).padStart(2, "0")).join("");
}

/** crypto.randomUUID exists only in secure contexts, so plain-http development falls back to random bytes. */
export function createSessionId(): string {
  return typeof crypto.randomUUID === "function" ? crypto.randomUUID() : randomHex(16);
}
