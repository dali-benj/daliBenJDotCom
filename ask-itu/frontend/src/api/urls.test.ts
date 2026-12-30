import { afterEach, describe, expect, it, vi } from "vitest";

import { apiUrl, joinBase, normaliseBase, safeExternalUrl, withQuery } from "./urls";

const BASE = "/portfolio/ask-itu/";

describe("normaliseBase", () => {
  it("returns one leading and one trailing slash", () => {
    expect(normaliseBase("/portfolio/ask-itu/")).toBe(BASE);
    expect(normaliseBase("portfolio/ask-itu")).toBe(BASE);
    expect(normaliseBase("//portfolio/ask-itu//")).toBe(BASE);
    expect(normaliseBase("/")).toBe("/");
    expect(normaliseBase("")).toBe("/");
  });
});

describe("joinBase", () => {
  it("keeps every path under the base", () => {
    expect(joinBase(BASE, "api/config")).toBe("/portfolio/ask-itu/api/config");
    expect(joinBase(BASE, "/api/config")).toBe("/portfolio/ask-itu/api/config");
    expect(joinBase("/portfolio/ask-itu", "api/chat/stream")).toBe("/portfolio/ask-itu/api/chat/stream");
    expect(joinBase("/", "api/config")).toBe("/api/config");
  });

  it("refuses absolute URLs, protocol-relative URLs and parent segments", () => {
    expect(() => joinBase(BASE, "https://example.org/api")).toThrow();
    expect(() => joinBase(BASE, "//example.org/api")).toThrow();
    expect(() => joinBase(BASE, "../other-app/api")).toThrow();
    expect(() => joinBase(BASE, "api/../../secret")).toThrow();
  });
});

describe("apiUrl", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("uses the build-time base path by default", () => {
    // Vitest always reports "/" as BASE_URL, so the production value is stubbed here;
    // scripts/check-dist.mjs verifies the value that the real build embeds.
    vi.stubEnv("BASE_URL", BASE);
    expect(apiUrl("config")).toBe("/portfolio/ask-itu/api/config");
    expect(apiUrl("chat/stream")).toBe("/portfolio/ask-itu/api/chat/stream");
  });

  it("encodes query parameters and skips undefined ones", () => {
    expect(apiUrl("graph", { doc_ids: "ITU-T Y.3100,ITU-R M.2083", depth: 1 }, BASE)).toBe(
      "/portfolio/ask-itu/api/graph?doc_ids=ITU-T+Y.3100%2CITU-R+M.2083&depth=1",
    );
    expect(apiUrl("graph", { doc_ids: undefined, depth: 1 }, BASE)).toBe("/portfolio/ask-itu/api/graph?depth=1");
    expect(withQuery("/x", {})).toBe("/x");
  });

  it("follows a different base path", () => {
    expect(apiUrl("tools", {}, "/")).toBe("/api/tools");
    expect(apiUrl("tools", {}, "/demo/")).toBe("/demo/api/tools");
  });
});

describe("safeExternalUrl", () => {
  it("accepts https links to official source hosts", () => {
    expect(safeExternalUrl("https://www.itu.int/rec/T-REC-Y.3100")).toBe("https://www.itu.int/rec/T-REC-Y.3100");
    expect(safeExternalUrl("https://datatracker.ietf.org/liaison/2304/")).toBe("https://datatracker.ietf.org/liaison/2304/");
    expect(safeExternalUrl("https://data360api.worldbank.org/data360/data?DATABASE_ID=ITU_DH")).not.toBeNull();
  });

  it("rejects the host site, other hosts, other schemes and look-alike hosts", () => {
    expect(safeExternalUrl("https://dalibenj.com/")).toBeNull();
    expect(safeExternalUrl("https://dalibenj.com/portfolio/")).toBeNull();
    expect(safeExternalUrl("https://example.org/itu.int")).toBeNull();
    expect(safeExternalUrl("https://itu.int.example.org/")).toBeNull();
    expect(safeExternalUrl("https://notitu.int/")).toBeNull();
    expect(safeExternalUrl("http://www.itu.int/rec/T-REC-Y.3100")).toBeNull();
    expect(safeExternalUrl("javascript:alert(1)")).toBeNull();
    expect(safeExternalUrl("https://user:pw@www.itu.int/")).toBeNull();
    expect(safeExternalUrl("/portfolio/")).toBeNull();
    expect(safeExternalUrl("RR 5.430A")).toBeNull();
    expect(safeExternalUrl(null)).toBeNull();
  });
});
