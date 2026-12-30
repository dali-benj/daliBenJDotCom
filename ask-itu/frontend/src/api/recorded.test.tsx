/**
 * Contract tests against responses recorded from the real web backend and the real MCP server
 * (files in mock/recorded/). The other tests run on the illustrative mock; these keep the types,
 * the reducer and the views in step with what the backend really sends.
 *
 * The two "live" recordings were made with a local stand-in for the LLM provider: the tool calls,
 * the envelopes and the citation validator are real, the model text is not.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { renderToString } from "preact-render-to-string";
import { describe, expect, it } from "vitest";

import { Answer, REPLAY_NOTE } from "../components/Answer";
import { ConnectDialog } from "../components/ConnectDialog";
import { Footer } from "../components/Footer";
import { ReferenceCheck } from "../components/ReferenceCheck";
import { ScopeDialog } from "../components/ScopeDialog";
import { UnderTheHood } from "../components/UnderTheHood";
import { groupBySource, tally } from "../graph/model";
import { parseMarkdown, type Block, type Inline } from "../markdown/parse";
import { anchorSourceUrls, citedSourceUrls, graphTargetForAnchor, resolveCitation } from "../state/citations";
import { formatUtc, sourceName } from "../state/labels";
import { initialTurnState, turnReducer, type TurnState } from "../state/reducer";
import { sourcesOf } from "../state/sources";
import { readErrorBody } from "./client";
import { GATEWAY_EVENT_TYPES, type AppConfig, type GatewayEvent, type GraphResponse, type ToolCatalog } from "./types";

interface Recorded {
  type: string;
  data: Record<string, unknown>;
}

function load<T>(name: string): T {
  const path = fileURLToPath(new URL(`../../mock/recorded/${name}`, import.meta.url));
  return JSON.parse(readFileSync(path, "utf-8")) as T;
}

function toEvents(recorded: Recorded[]): GatewayEvent[] {
  return recorded.map((event) => ({ ...event.data, type: event.type }) as unknown as GatewayEvent);
}

function play(name: string, promptId: string | null = null): TurnState {
  const started = turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId });
  return turnReducer(started, { type: "turn/events", events: toEvents(load<Recorded[]>(name)) });
}

function citationsIn(blocks: Block[]): string[] {
  const found: string[] = [];
  const inline = (nodes: Inline[]): void => {
    for (const node of nodes) {
      if (node.type === "citation") {
        found.push(node.anchor);
      } else if (node.type === "strong" || node.type === "em") {
        inline(node.children);
      }
    }
  };
  const block = (item: Block): void => {
    if (item.type === "heading" || item.type === "paragraph") {
      inline(item.children);
    } else if (item.type === "list") {
      for (const entry of item.items) {
        inline(entry.children);
        if (entry.sublist) {
          block(entry.sublist);
        }
      }
    } else if (item.type === "table") {
      item.header.forEach(inline);
      item.rows.forEach((row) => row.forEach(inline));
    }
  };
  blocks.forEach(block);
  return found;
}

const config = load<AppConfig>("api-config.json");
const noop = (): void => undefined;

function answerHtml(turn: TurnState): string {
  const example = config.hero_prompts.find((prompt) => prompt.id === turn.promptId) ?? null;
  return renderToString(
    <Answer
      config={config}
      turn={turn}
      example={example}
      sources={sourcesOf(turn)}
      selectedAnchor={null}
      retryInS={0}
      hood={false}
      referenceTarget={() => null}
      onCite={noop}
      onShowLookup={noop}
      onShowReference={noop}
    />,
  );
}

function hoodHtml(turn: TurnState, selectedCallId: string | null = null, highlightedAnchor: string | null = null): string {
  return renderToString(
    <UnderTheHood
      config={config}
      turn={turn}
      catalogSize={13}
      selectedCallId={selectedCallId}
      highlightedAnchor={highlightedAnchor}
      revealToken={0}
      citedUrls={citedSourceUrls(turn)}
      graphTarget={null}
      graphRevealToken={0}
      onGraphTarget={noop}
    />,
  );
}
const REPLAYS = ["hero-5g-midband", "rr-footnote-5430a", "itu-ietf-liaisons"] as const;
const ALL_TURNS = [
  ...REPLAYS.map((id) => `turn-replay-${id}.json`),
  "turn-custom-no-llm.json",
  "turn-live-citation-warning.json",
  "turn-live-not-found.json",
  "turn-live-provider-fails-then-replay.json",
];

describe("recorded api/config, api/tools and api/graph", () => {
  it("has every field the views read, with the types they expect", () => {
    expect(config.app.public_mcp_url).toBe(`${config.app.public_base_url}/mcp`);
    expect(config.hero_prompts.map((prompt) => prompt.id)).toEqual([...REPLAYS]);
    expect(config.hero_prompts.filter((prompt) => prompt.is_hero).map((prompt) => prompt.suites)).toEqual([["A", "B", "C"]]);
    expect(config.hero_prompts.every((prompt) => prompt.replay_available && prompt.title && prompt.subtitle && prompt.prompt)).toBe(true);
    expect(config.llm).toEqual({ available: false, model: null, reason: "NO_API_KEY" });
    expect(Object.values(config.limits).every((value) => Number.isInteger(value) && value > 0)).toBe(true);
    expect(config.disclaimer).toMatch(/Not affiliated with or endorsed by the ITU/);
    const corpus = config.corpus;
    expect(corpus).not.toBeNull();
    expect(typeof corpus?.rr_slice.start_mhz).toBe("number");
    expect(formatUtc(corpus?.built_utc)).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC$/);
  });

  it("renders the footer, the scope dialog and the connect dialog from the real payloads", () => {
    const catalog = load<ToolCatalog>("api-tools.json");
    expect(catalog.tools).toHaveLength(13);
    expect(catalog.tools.every((tool) => ["A", "B", "C"].includes(tool.suite) && tool.annotations.readOnlyHint && !tool.annotations.destructiveHint)).toBe(true);
    const footer = renderToString(<Footer corpus={config.corpus} version={config.app.version} />);
    expect(footer).toContain(`(${config.corpus?.rr_footnotes} footnotes)`);
    const scope = renderToString(<ScopeDialog open config={config} onClose={noop} />);
    expect(scope).toContain(`${config.corpus?.recommendations} public ITU-R and ITU-T Recommendations`);
    const connect = renderToString(<ConnectDialog open config={config} catalog={catalog} catalogError={null} onRetryCatalog={noop} onClose={noop} />);
    expect(connect).toContain(config.app.public_mcp_url);
    expect(connect).toContain(`${catalog.tools.length} tools`);
    expect((connect.match(/READ-ONLY/g) ?? []).length).toBe(13);
  });

  it("gets a consistent default graph", () => {
    const { graph, envelope } = load<GraphResponse>("api-graph-default.json");
    const ids = new Set(graph.nodes.map((node) => node.id));
    expect(graph.edges.every((edge) => ids.has(edge.source) && ids.has(edge.target))).toBe(true);
    expect(graph.seed_doc_ids.every((id) => ids.has(id))).toBe(true);
    expect(graph.summary.nodes).toBe(graph.nodes.length);
    expect(graph.summary.edges).toBe(graph.edges.length);
    expect(envelope.provenance.source_system).toBe("ITU_STANDARDS_GRAPH");
    // The reference check counts every citation once and groups it under the document that makes it.
    const counts = tally(graph);
    expect(counts.replaced).toBe(graph.summary.superseded_references);
    expect(counts.inconsistent).toBe(graph.summary.version_drifts);
    expect(counts.replaced + counts.inconsistent + counts.unmatched + counts.current).toBe(graph.edges.length);
    const groups = groupBySource(graph);
    expect(groups.reduce((sum, group) => sum + group.findings.length + group.current.length, 0)).toBe(graph.edges.length);
    const html = renderToString(<ReferenceCheck graph={graph} selected={null} revealToken={0} />);
    expect(html).toContain(`<strong>${counts.replaced}</strong> cite a replaced edition`);
    expect(html).toContain("The edition in force is");
    expect(html).toContain("Replaced edition");
  });

  it("reads the error bodies of the real backend", () => {
    const errors = load<Record<string, { status: number; retry_after?: string; body: unknown }>>("api-errors.json");
    expect(errors.rate_limited?.status).toBe(429);
    expect(Number(errors.rate_limited?.retry_after)).toBeGreaterThan(0);
    expect(readErrorBody(errors.rate_limited?.body)).toEqual({ code: "RATE_LIMITED", message: "Too many requests. Limit: 10 per 60 s per address." });
    expect(errors.prompt_too_long?.status).toBe(422);
    expect(readErrorBody(errors.prompt_too_long?.body)).toEqual({ code: "VALIDATION_ERROR", message: "The prompt is longer than 2000 characters." });
  });
});

describe("recorded SSE streams", () => {
  it.each(ALL_TURNS)("%s uses only known event types, in sequence, from meta to done", (name) => {
    const recorded = load<Recorded[]>(name);
    expect(recorded.every((event) => (GATEWAY_EVENT_TYPES as readonly string[]).includes(event.type))).toBe(true);
    expect(recorded.map((event) => event.data.seq)).toEqual(recorded.map((_, index) => index));
    expect(recorded[0]?.type).toBe("meta");
    expect(recorded.at(-1)?.type).toBe("done");
    const turn = play(name);
    expect(turn.phase).toBe("done");
    expect(turn.error).toBeNull();
    expect(turn.toolCalls.every((call) => call.result !== null)).toBe(true);
    expect(turn.summary?.toolCalls).toBe(turn.toolCalls.length);
    expect(new Set(turn.toolCalls.map((call) => call.callId)).size).toBe(turn.toolCalls.length);
  });

  it.each(ALL_TURNS)("%s: every citation in the answer resolves to a tool call of the turn", (name) => {
    const turn = play(name);
    const cited = citationsIn(parseMarkdown(turn.answer));
    expect(turn.answer.includes("[[")).toBe(cited.length > 0);
    expect((turn.answer.match(/\[\[/g) ?? []).length).toBe(cited.length); // nothing is left as raw brackets
    const callIds = new Set(turn.toolCalls.map((call) => call.callId));
    for (const anchor of cited) {
      const citation = resolveCitation(turn, anchor);
      expect(citation.status, anchor).toBe("anchored");
      expect(callIds.has(citation.callId ?? ""), anchor).toBe(true);
    }
    expect(new Set(cited)).toEqual(new Set(turn.citations?.anchors.map((entry) => entry.anchor)));
  });

  it.each(REPLAYS)("replay of %s is labelled as a replay and names the degraded LLM", (id) => {
    const turn = play(`turn-replay-${id}.json`, id);
    expect(turn.mode).toBe("CACHED_REPLAY");
    expect(turn.replay).toMatchObject({ synthesis: "scripted", reason: "NO_API_KEY" });
    expect(turn.promptId).toBe(id);
    expect(turn.citations?.validated).toBe(true);
    expect(turn.banners.map((banner) => banner.id)).toContain("LLM:NO_API_KEY");
    expect(turn.banners.every((banner) => sourceName(banner.source) !== banner.source)).toBe(true); // every source has a readable name
    const html = answerHtml(turn);
    expect(html).toContain(REPLAY_NOTE);
    expect(html).toContain("Live answers are off because no language model is connected.");
    expect(html).toContain("Checked:");
    expect(html).not.toContain("cite--warn");
    expect(html).toContain(config.hero_prompts.find((prompt) => prompt.id === id)?.title);
    expect(hoodHtml(turn)).toContain("The text is a fixed summary built from the lookup results, without a language model.");
    // Every number in the answer has its row in the list of sources, with a link to the official record.
    const sources = sourcesOf(turn);
    expect(sources.map((source) => source.n)).toEqual(sources.map((_, index) => index + 1));
    expect(sources.length).toBe(turn.citations?.anchors.length);
    expect(sources.every((source) => source.url?.startsWith("https://"))).toBe(true);
    expect((html.match(/class="source"/g) ?? []).length).toBe(sources.length);
  });

  it("hero replay: three suites, the graph of this turn, and both degradation banners", () => {
    const turn = play("turn-replay-hero-5g-midband.json", "hero-5g-midband");
    expect(new Set(turn.toolCalls.map((call) => call.suite))).toEqual(new Set(["A", "B", "C"]));
    expect(turn.toolCalls.every((call) => call.initiatedBy === "script" && call.result?.cacheStatus && call.result.verificationStatus)).toBe(true);
    expect(turn.banners.map((banner) => banner.id)).toEqual(["LLM:NO_API_KEY", "WB_DATA360_ITU_DH:DATA360_MIRROR"]);
    expect(turn.graphCallId).toBe(turn.toolCalls.find((call) => call.tool === "get_conflict_subgraph")?.callId);
    expect(graphTargetForAnchor("ITU-T Y.3102 -> ITU-T Y.3150 (2018)", turn.graph)?.kind).toBe("edge");
    expect(graphTargetForAnchor("ITU-T Y.3102", turn.graph)).toEqual({ kind: "node", id: "ITU-T Y.3102" });
    expect(graphTargetForAnchor("RR 5.430A", turn.graph)).toBeNull();
    // The reference check belongs to the turn that produced it: the next question starts without one.
    expect(turnReducer(turn, { type: "turn/started", prompt: "next", promptId: null }).graph).toBeNull();
    const sources = sourcesOf(turn);
    expect(sources.find((source) => source.anchor === "IT_NET_USER:KEN:2024")?.label).toBe(
      "Percentage of individuals using the internet (ITU): Kenya, 2024",
    );
    expect(sources.find((source) => source.anchor === "RR 5.430A")?.label).toBe("Radio Regulations, footnote 5.430A");
    expect(sources.find((source) => source.anchor === "RR Art.5 3400-3600 MHz R1")?.label).toBe(
      "Radio Regulations, Article 5: 3\u00A0400 to 3\u00A0600 MHz, Region 1",
    );
    expect(sources.find((source) => source.anchor === "ITU-T Y.3102 -> ITU-T Y.3150 (2018)")?.label).toBe(
      "ITU-T Y.3102 cites ITU-T Y.3150, edition 2018",
    );
    expect(hoodHtml(turn)).toContain("Reference check: do these standards cite outdated documents?");
  });

  it("hero replay: every cited anchor and most listed anchors lead to an official page", () => {
    const turn = play("turn-replay-hero-5g-midband.json", "hero-5g-midband");
    const cited = citedSourceUrls(turn);
    expect(cited.size).toBe(turn.citations?.anchors.length);
    expect(cited.get("IT_NET_USER:KEN:2024")).toMatch(/^https:\/\/datahub\.itu\.int\//);
    expect(cited.get("RR 5.430A")).toBe("https://www.itu.int/pub/R-REG-RR-2024");
    expect(cited.get("ITU-T Y.3102 -> ITU-T Y.3150 (2018)")).toMatch(/^https:\/\/www\.itu\.int\/rec\/T-REC-Y\.3150/);

    // The same links are found in the tool data itself, so anchors that the answer did not cite are linked too.
    const byTool = new Map(turn.toolCalls.map((call) => [call.tool, anchorSourceUrls(call.result?.envelope)]));
    expect(byTool.get("compare_countries_connectivity")?.get("MOB_COV_5G:MAR:2023")).toMatch(/^https:\/\/datahub\.itu\.int\//);
    expect(byTool.get("compare_countries_connectivity")?.get("ACT_MOB_SB")).toMatch(/^https:\/\/datahub\.itu\.int\//);
    expect(byTool.get("lookup_rr_article_allocation")?.get("RR Art.5 3400-3600 MHz R1")).toBe("https://www.itu.int/pub/R-REG-RR-2024");
    expect(byTool.get("get_conflict_subgraph")?.get("ITU-T Y.3102")).toMatch(/^https:\/\/www\.itu\.int\/rec\//);
    for (const call of turn.toolCalls) {
      const anchors = call.result?.envelope.provenance.exact_anchors ?? [];
      const linked = anchors.filter((anchor) => cited.has(anchor) || anchorSourceUrls(call.result?.envelope).has(anchor));
      expect(linked.length / anchors.length, call.tool).toBeGreaterThanOrEqual(0.5);
    }
    const trace = hoodHtml(turn, turn.toolCalls[0]?.callId ?? null, "IT_NET_USER:KEN:2024");
    expect(trace).toMatch(/anchor--highlighted"><a href="https:\/\/datahub\.itu\.int\/[^"]*"[^>]*>IT_NET_USER:KEN:2024/);
    for (const link of [...trace.matchAll(/<a [^>]*>/g)].map((match) => match[0])) {
      expect(link).toMatch(/href="https:\/\/(datahub\.itu\.int|www\.itu\.int|data360api\.worldbank\.org)\//);
      expect(link).toContain('rel="noopener noreferrer"');
    }
    expect(trace).toContain("Shortened");
    expect(trace).toContain("5 of 5 finished");
    expect(trace).toContain("Comparing countries on connectivity statistics");
  });

  it("custom prompt without an LLM: a notice, a banner, no error and no citation line", () => {
    const turn = play("turn-custom-no-llm.json");
    expect(turn.mode).toBe("CACHED_REPLAY");
    expect(turn.replay).toBeNull();
    expect(turn.toolCalls).toEqual([]);
    expect(turn.banners).toMatchObject([{ id: "LLM:NO_API_KEY", level: "warning", source: "LLM" }]);
    expect(turn.answer).toContain("What still works");
    const html = answerHtml(turn);
    expect(html).toContain(REPLAY_NOTE);
    expect(html).toContain("Live answers are off because no language model is connected.");
    expect(html).toContain(config.app.public_mcp_url);
    expect(html).not.toContain("Checked:");
    expect(html).not.toContain('role="alert"');
    expect(hoodHtml(turn)).toContain("None ran for this question.");
  });

  it("live turn whose answer failed the citation check: the warning lists what was stripped and removed", () => {
    const turn = play("turn-live-citation-warning.json");
    expect(turn.mode).toBe("LIVE");
    expect(turn.model).toBeTruthy();
    expect(turn.summary?.usage).toMatchObject({ input_tokens: expect.any(Number), output_tokens: expect.any(Number) });
    expect(turn.toolCalls.map((call) => call.initiatedBy)).toEqual(["llm", "llm", "orchestrator"]);
    expect(turn.citations?.validated).toBe(false);
    expect(turn.citations?.unanchored).toEqual(["RR 9.999Z"]);
    expect(turn.citations?.removed).toHaveLength(2);
    expect(turn.answer).not.toContain("9.999Z");
    expect(turn.answer).toContain("Statement removed by the citation validator");
    const html = answerHtml(turn);
    expect(html).toContain("Part of the draft answer was removed.");
    expect(html).toContain("1 citation matches a looked-up record; 3 parts of the draft did not, so the gateway took them out.");
    expect(html).toContain("RR 9.999Z");
    expect(html).toContain("<em>[Statement removed by the citation validator: no matching tool result.]</em>");
    expect(html).not.toContain(REPLAY_NOTE);
    const hood = hoodHtml(turn);
    expect(hood).toContain(`${turn.model} read the question`);
    expect(hood).toContain("It took out 2 statements and 1 reference that no record supports.");
  });

  it("live turn with NOT_FOUND results: the pills say so and no banner is raised", () => {
    const turn = play("turn-live-not-found.json");
    expect(turn.toolCalls.map((call) => call.result?.verificationStatus)).toEqual(["NOT_FOUND", "NOT_FOUND"]);
    expect(turn.toolCalls.every((call) => call.result?.isError === false)).toBe(true);
    expect(turn.banners).toEqual([]);
    const trace = hoodHtml(turn);
    expect(trace).toContain("Not found");
    expect(trace).toContain("v1 corpus covers"); // the corpus boundary message of the tool is shown as a note
  });

  it("live turn with a truncated footnote result: the pill, the server's notice and the omitted numbers are shown", () => {
    const turn = play("turn-live-truncated-footnotes.json");
    expect(turn.phase).toBe("done");
    const call = turn.toolCalls.find((candidate) => candidate.tool === "resolve_rr_footnote");
    expect(call?.result?.truncated).toBe(true);
    const data = call?.result?.envelope?.data as { footnotes: unknown[]; omitted_footnote_ids: string[] };
    expect(data.omitted_footnote_ids.length).toBeGreaterThan(0);
    expect(data.footnotes.length + data.omitted_footnote_ids.length).toBe(call?.result?.envelope?.total_available);
    const trace = hoodHtml(turn, call?.callId ?? null);
    expect(trace).toContain("Shortened: 15 available");
    expect(trace).toContain("Not returned: " + data.omitted_footnote_ids.join(", "));
    expect(turn.citations?.validated).toBe(true);
  });

  it("provider failure inside a live turn: the view ends as a labelled replay with the failure named", () => {
    const turn = play("turn-live-provider-fails-then-replay.json", "hero-5g-midband");
    expect(turn.mode).toBe("CACHED_REPLAY");
    expect(turn.replay?.reason).toBe("PROVIDER_UNREACHABLE");
    expect(turn.banners.find((banner) => banner.source === "LLM")).toMatchObject({ level: "error", code: "LLM_UNREACHABLE" });
    const ids = turn.toolCalls.map((call) => call.callId);
    expect(ids.filter((id) => !id.startsWith("r")).length).toBeGreaterThan(0); // calls of the live attempt stay in the trace
    expect(ids.filter((id) => id.startsWith("rc")).length).toBe(5);
    expect(turn.citations?.anchors.every((entry) => ids.includes(entry.call_id))).toBe(true);
    const html = answerHtml(turn);
    expect(html).toContain(REPLAY_NOTE);
    expect(html).toContain("Live answers are off because the language model service could not be reached.");
  });
});
