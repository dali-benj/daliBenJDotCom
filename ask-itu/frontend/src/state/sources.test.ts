import { describe, expect, it } from "vitest";

import { scriptFor } from "../../mock/illustrative-turns";
import type { GatewayEvent } from "../api/types";
import { initialTurnState, turnReducer, type TurnState } from "./reducer";
import { citedAnchors, describeAnchor, shortUrl, sourcesOf } from "./sources";

function playTurn(promptId: string): TurnState {
  const events = scriptFor({ prompt: "p", promptId, replay: null }).events.map(
    (event, seq) => ({ ...event.data, type: event.type, seq, t_ms: seq }) as unknown as GatewayEvent,
  );
  const started = turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId });
  return turnReducer(started, { type: "turn/events", events });
}

describe("citedAnchors", () => {
  it("returns each anchor once, in the order of first appearance", () => {
    expect(citedAnchors("A [[RR 5.430A]] and B [[IETF-LS-2304]], again [[RR 5.430A]] and [[ X ]].")).toEqual([
      "RR 5.430A",
      "IETF-LS-2304",
      "X",
    ]);
    expect(citedAnchors("No citation here, and an unfinished one [[RR 5.4")).toEqual([]);
    expect(citedAnchors("[[]] [[  ]]")).toEqual([]);
  });
});

describe("describeAnchor", () => {
  it("names Radio Regulations records", () => {
    expect(describeAnchor("RR 5.430A")).toBe("Radio Regulations, footnote 5.430A");
    expect(describeAnchor("RR Art.5 3400-3600 MHz R1")).toBe("Radio Regulations, Article 5: 3\u00A0400 to 3\u00A0600 MHz, Region 1");
    expect(describeAnchor("RR Art.5 24.25-27.5 GHz R3")).toBe("Radio Regulations, Article 5: 24.25 to 27.5 GHz, Region 3");
  });

  it("names a statistic with the indicator and country names found in the lookup result", () => {
    const data = {
      indicator: { code: "IT_NET_USER", name: "Individuals using the Internet" },
      countries: [{ iso3: "KEN", name: "Kenya", observations: [] }],
    };
    expect(describeAnchor("IT_NET_USER:KEN:2024", data)).toBe("Individuals using the Internet: Kenya, 2024");
    expect(describeAnchor("IT_NET_USER:MAR:2024", data)).toBe("Individuals using the Internet: MAR, 2024");
    // Results name these fields differently from one lookup to the next.
    const comparison = { comparison: [{ indicator_code: "MOB_COV_5G", indicator_name: "Population covered by 5G", observations: [{ country: "Kenya", iso3: "KEN" }] }] };
    expect(describeAnchor("MOB_COV_5G:KEN:2024", comparison)).toBe("Population covered by 5G: Kenya, 2024");
    expect(describeAnchor("MOB_COV_5G:KEN:2024")).toBe("ITU statistic MOB_COV_5G: KEN, 2024");
    expect(describeAnchor("IT_NET_USER", data)).toBe("Individuals using the Internet (definition of the statistic)");
    expect(describeAnchor("IT_NET_USER")).toBe("ITU statistic IT_NET_USER");
  });

  it("names liaison statements, citations between standards and clauses", () => {
    expect(describeAnchor("IETF-LS-2304")).toBe("Liaison statement 2304");
    expect(describeAnchor("ITU-T Y.3102 -> ITU-T Y.3150 (2018)")).toBe("ITU-T Y.3102 cites ITU-T Y.3150, edition 2018");
    expect(describeAnchor("ITU-T Y.3102 -> ITU-T Y.3150")).toBe("ITU-T Y.3102 cites ITU-T Y.3150");
    expect(describeAnchor("ITU-T Y.3100 \u00A73.2.6")).toBe("ITU-T Y.3100, clause 3.2.6");
  });

  it("shortens URLs, adds a document title when one is known, and leaves unknown formats alone", () => {
    expect(describeAnchor("https://datatracker.ietf.org/liaison/2304/")).toBe("datatracker.ietf.org/\u2026/2304");
    expect(shortUrl("https://www.itu.int/")).toBe("www.itu.int");
    expect(shortUrl("not a url")).toBe("not a url");
    expect(describeAnchor("ITU-T Y.3100", undefined, (id) => (id === "ITU-T Y.3100" ? "Terms and definitions" : null))).toBe(
      "ITU-T Y.3100: Terms and definitions",
    );
    expect(describeAnchor("ITU-T Y.3100")).toBe("ITU-T Y.3100");
    expect(describeAnchor("RR5-93")).toBe("RR5-93");
  });
});

describe("sourcesOf", () => {
  const turn = playTurn("hero-5g-midband");
  const sources = sourcesOf(turn);

  it("numbers the backed anchors from 1 in reading order and leaves out the others", () => {
    expect(sources.map((source) => source.n)).toEqual(sources.map((_, index) => index + 1));
    expect(sources.map((source) => source.anchor)).toEqual(
      citedAnchors(turn.answer).filter((anchor) => !turn.citations?.unanchored.includes(anchor) && !turn.citations?.removed.includes(anchor)),
    );
    expect(sources.some((source) => source.anchor === "RR 5.433A")).toBe(false);
    expect(sources.length).toBeGreaterThan(5);
  });

  it("gives every source the lookup that returned it and a plain origin", () => {
    for (const source of sources) {
      expect(turn.toolCalls.some((call) => call.callId === source.callId)).toBe(true);
      expect(source.tool).not.toBeNull();
      expect(source.origin).not.toBeNull();
      expect(source.label).not.toBe("");
    }
    expect(sources.find((source) => source.anchor === "RR 5.430A")?.origin).toBe("ITU Radio Regulations, edition of 2024");
    expect(sources.find((source) => source.anchor === "ITU-T Y.3100")?.label).toMatch(/^ITU-T Y\.3100: /);
  });

  it("returns nothing before an answer exists", () => {
    expect(sourcesOf(initialTurnState)).toEqual([]);
  });
});
