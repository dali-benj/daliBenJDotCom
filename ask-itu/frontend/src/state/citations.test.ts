import { describe, expect, it } from "vitest";

import { HERO_SEEDS, mockGraph } from "../../mock/illustrative-fixtures";
import { scriptFor } from "../../mock/illustrative-turns";
import type { GatewayEvent } from "../api/types";
import { graphTargetForAnchor, resolveCitation, sourceUrlForAnchor } from "./citations";
import { initialTurnState, turnReducer, type TurnState } from "./reducer";

function playHero(withoutCitationsEvent = false): TurnState {
  const script = scriptFor({ prompt: "p", promptId: "hero-5g-midband", replay: null });
  const events = script.events
    .filter((event) => !(withoutCitationsEvent && (event.type === "citations" || event.type === "done")))
    .map((event, seq) => ({ ...event.data, type: event.type, seq, t_ms: seq }) as unknown as GatewayEvent);
  const started = turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId: "hero-5g-midband" });
  return turnReducer(started, { type: "turn/events", events });
}

describe("resolveCitation", () => {
  const turn = playHero();

  it("maps a validated anchor to the tool call that returned it", () => {
    expect(resolveCitation(turn, "IT_NET_USER:KEN:2024")).toMatchObject({ status: "anchored", callId: "call-1", tool: "compare_countries_connectivity" });
    expect(resolveCitation(turn, "ITU-T Y.3102 -> ITU-T Y.3150 (2018)")).toMatchObject({ status: "anchored", callId: "call-6" });
  });

  it("flags an anchor the validator listed as unanchored", () => {
    expect(resolveCitation(turn, "RR 5.433A")).toEqual({ anchor: "RR 5.433A", status: "unanchored", callId: null, tool: null, sourceUrl: null });
  });

  it("flags an anchor that no tool result carries", () => {
    expect(resolveCitation(turn, "RR 5.999")).toMatchObject({ status: "unanchored", callId: null });
  });

  it("lets a removed verdict win even when a tool result carries the same string", () => {
    const edited: TurnState = { ...turn, citations: { validated: false, anchors: [], unanchored: [], removed: ["RR 5.430A"] } };
    expect(resolveCitation(edited, "RR 5.430A")).toMatchObject({ status: "removed", callId: null });
  });

  it("resolves against tool provenance while the stream is still running (no citations event yet)", () => {
    const streaming = playHero(true);
    expect(streaming.citations).toBeNull();
    expect(resolveCitation(streaming, "RR 5.430A")).toMatchObject({ status: "anchored", callId: "call-3", tool: "lookup_rr_article_allocation" });
    expect(resolveCitation(streaming, "RR 5.433A").status).toBe("unanchored");
  });

  it("offers a link only for URL anchors on official hosts", () => {
    const streaming = playHero(true);
    expect(resolveCitation(streaming, "https://datatracker.ietf.org/liaison/2304/").sourceUrl).toBe("https://datatracker.ietf.org/liaison/2304/");
    expect(resolveCitation(streaming, "RR 5.430A").sourceUrl).toBeNull();
  });
});

describe("graphTargetForAnchor", () => {
  const graph = mockGraph(HERO_SEEDS);

  it("matches edge anchors, document ids and clause anchors", () => {
    expect(graphTargetForAnchor("ITU-T Y.3102 -> ITU-T Y.3150 (2018)", graph)).toEqual({ kind: "edge", id: "e102" });
    expect(graphTargetForAnchor("ITU-T Y.3100", graph)).toEqual({ kind: "node", id: "ITU-T Y.3100" });
    expect(graphTargetForAnchor("ITU-T Y.3100 \u00A73.2.6", graph)).toEqual({ kind: "node", id: "ITU-T Y.3100" });
  });

  it("prefers the longest document id and does not match on a shared prefix", () => {
    expect(graphTargetForAnchor("ITU-T Y.3100-series Sup.44", graph)).toEqual({ kind: "node", id: "ITU-T Y.3100-series Sup.44" });
    expect(graphTargetForAnchor("ITU-T Y.31001", graph)).toBeNull();
  });

  it("returns null for anchors that are not graph elements or when there is no graph", () => {
    expect(graphTargetForAnchor("RR 5.430A", graph)).toBeNull();
    expect(graphTargetForAnchor("IT_NET_USER:KEN:2024", graph)).toBeNull();
    expect(graphTargetForAnchor("ITU-T Y.3100", null)).toBeNull();
  });
});

describe("sourceUrlForAnchor", () => {
  const data = {
    statements: [
      { anchor: "IETF-LS-2304", source_url: "https://datatracker.ietf.org/liaison/2304/" },
      { anchor: "IETF-LS-0001", source_url: "https://dalibenj.com/" },
      { anchor: "IETF-LS-0002" },
    ],
  };

  it("finds the source link of the record with that anchor", () => {
    expect(sourceUrlForAnchor(data, "IETF-LS-2304")).toBe("https://datatracker.ietf.org/liaison/2304/");
  });

  it("returns null for unknown anchors, missing links and links that are not official sources", () => {
    expect(sourceUrlForAnchor(data, "IETF-LS-9999")).toBeNull();
    expect(sourceUrlForAnchor(data, "IETF-LS-0002")).toBeNull();
    expect(sourceUrlForAnchor(data, "IETF-LS-0001")).toBeNull();
    expect(sourceUrlForAnchor(undefined, "x")).toBeNull();
  });
});
