/**
 * URL building under the deployment base path (REQ-CM-001, REQ-UI-001).
 * Every API and asset URL goes through here so that no request can leave /portfolio/ask-itu/.
 */

/** Returns the base with exactly one leading and one trailing slash ("/" for an empty base). */
export function normaliseBase(base: string): string {
  const trimmed = base.trim().replace(/^\/+|\/+$/g, "");
  return trimmed === "" ? "/" : `/${trimmed}/`;
}

/** Joins a path relative to the app root onto the base. Rejects anything that could escape it. */
export function joinBase(base: string, relativePath: string): string {
  if (/^[a-z][a-z0-9+.-]*:/i.test(relativePath) || relativePath.startsWith("//")) {
    throw new Error("Absolute URLs are not allowed: every request stays under the base path");
  }
  const segments = relativePath.split(/[?#]/, 1)[0]?.split("/") ?? [];
  if (segments.includes("..")) {
    throw new Error("Parent path segments are not allowed under the base path");
  }
  return `${normaliseBase(base)}${relativePath.replace(/^\/+/, "")}`;
}

export interface QueryParams {
  [name: string]: string | number | undefined;
}

/** Appends defined query parameters in the given order. */
export function withQuery(url: string, params: QueryParams): string {
  const query = new URLSearchParams();
  for (const [name, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") {
      query.set(name, String(value));
    }
  }
  const encoded = query.toString();
  return encoded === "" ? url : `${url}?${encoded}`;
}

/** URL of an API route, e.g. apiUrl("config") -> "/portfolio/ask-itu/api/config". */
export function apiUrl(route: string, params: QueryParams = {}, base: string = import.meta.env.BASE_URL): string {
  return withQuery(joinBase(base, `api/${route.replace(/^\/+/, "")}`), params);
}

/**
 * Outbound links are limited to official https source documents taken from tool data
 * (REQ-DC-010). Returns null for anything else, including links into the host site.
 */
export function safeExternalUrl(candidate: string | null | undefined): string | null {
  if (!candidate) {
    return null;
  }
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return null;
  }
  if (parsed.protocol !== "https:" || parsed.username !== "" || parsed.password !== "") {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  const allowed = OFFICIAL_SOURCE_HOSTS.some((suffix) => host === suffix || host.endsWith(`.${suffix}`));
  return allowed ? parsed.toString() : null;
}

/** Hosts of the official public sources the gateway cites (SAD VC-07.3). */
export const OFFICIAL_SOURCE_HOSTS: readonly string[] = ["itu.int", "ietf.org", "worldbank.org", "rfc-editor.org"];
