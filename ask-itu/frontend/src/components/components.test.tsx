import { renderToString } from "preact-render-to-string";
import { describe, expect, it } from "vitest";

import { HERO_SEEDS, mockConfig, mockGraph, mockToolCatalog } from "../../mock/illustrative-fixtures";
import { scriptFor } from "../../mock/illustrative-turns";
import type { GatewayEvent } from "../api/types";
import { secondsUntil } from "../hooks/useCountdown";
import { citedSourceUrls } from "../state/citations";
import { formatBand, formatBytes, formatDuration, formatLatency, formatUtc, formatWait, plainSourceName, replayReason, sourceName, toolAction } from "../state/labels";
import { initialTurnState, turnReducer, type TurnState } from "../state/reducer";
import { sourcesOf } from "../state/sources";
import { Answer, REPLAY_NOTE, summaryLine } from "./Answer";
import { AppBar, UNOFFICIAL_BADGE } from "./AppBar";
import { AskBox } from "./AskBox";
import { Banners } from "./Banners";
import { clientSnippets } from "./ConnectDialog";
import { Examples, orderPrompts } from "./Examples";
import { corpusBoundary, Footer, FOOTER_STATEMENT } from "./Footer";
import { HEADLINE, Lead, Topics } from "./Intro";
import { prettyJson, tokenizeJson } from "./JsonView";
import { ReferenceCheck } from "./ReferenceCheck";
import { UnderTheHood } from "./UnderTheHood";

const MCP_URL = "https://dalibenj.com/portfolio/ask-itu/mcp";
const config = mockConfig(false);

function playTurn(promptId: string, replay: "DAILY_BUDGET_EXHAUSTED" | null = null): TurnState {
  const events = scriptFor({ prompt: "p", promptId, replay }).events.map(
    (event, seq) => ({ ...event.data, type: event.type, seq, t_ms: seq }) as unknown as GatewayEvent,
  );
  const started = turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId });
  return turnReducer(started, { type: "turn/events", events });
}

const noop = (): void => undefined;

function answerHtml(turn: TurnState, options: { hood?: boolean; retryInS?: number } = {}): string {
  const example = config.hero_prompts.find((prompt) => prompt.id === turn.promptId) ?? null;
  return renderToString(
    <Answer
      config={config}
      turn={turn}
      example={example}
      sources={sourcesOf(turn)}
      selectedAnchor={null}
      retryInS={options.retryInS ?? 0}
      hood={options.hood ?? false}
      referenceTarget={() => (options.hood ? { kind: "node", id: "ITU-T Y.3100" } : null)}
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

const askHtml = (appConfig = config, asked = false, retryInS = 0, dailyLimit = false): string =>
  renderToString(<AskBox config={appConfig} busy={false} asked={asked} retryInS={retryInS} dailyLimit={dailyLimit} onAsk={noop} onStop={noop} />);

describe("client snippets (REQ-UI-005)", () => {
  const snippets = clientSnippets(MCP_URL);
  const byId = Object.fromEntries(snippets.map((snippet) => [snippet.id, snippet.code]));

  it("covers Claude Code, a generic mcpServers block, VS Code and local stdio", () => {
    expect(byId["claude-code"]).toBe(`claude mcp add --transport http one-itu ${MCP_URL}`);
    expect(JSON.parse(byId["generic-json"] ?? "")).toEqual({ mcpServers: { "one-itu": { type: "http", url: MCP_URL } } });
    expect(JSON.parse(byId.vscode ?? "")).toEqual({ servers: { "one-itu": { type: "http", url: MCP_URL } } });
    expect(byId.stdio).toBe("uv run python -m mcp_server");
  });

  it("uses the URL from the configuration, not a built-in one", () => {
    expect(clientSnippets("https://example.test/base/mcp")[0]?.code).toContain("https://example.test/base/mcp");
  });
});

describe("application chrome (REQ-DC-009, REQ-DC-010, REQ-US-002)", () => {
  it("shows the unofficial badge and no link in the top bar", () => {
    const out = renderToString(<AppBar onConnect={noop} onScope={noop} />);
    expect(UNOFFICIAL_BADGE).toBe("Unofficial prototype, not an ITU service");
    expect(out).toContain(UNOFFICIAL_BADGE);
    expect(out).toContain("One-ITU Intelligence Gateway");
    expect(out).toContain("What it covers");
    expect(out).toContain("For developers");
    expect(out).not.toContain("<a ");
    // The badge stays when the page has not loaded and offers no dialog yet.
    const bare = renderToString(<AppBar />);
    expect(bare).toContain(UNOFFICIAL_BADGE);
    expect(bare).not.toContain("<button");
  });

  it("states non-affiliation and the corpus boundary in the footer, with no link", () => {
    const out = renderToString(<Footer corpus={config.corpus} version="1.0.0" />);
    expect(out).toContain(FOOTER_STATEMENT);
    expect(FOOTER_STATEMENT).toContain("Not affiliated with or endorsed by the International Telecommunication Union");
    expect(out).toContain("3300\u20133800 MHz (27 footnotes) and 20 public ITU-R and ITU-T Recommendations");
    expect(out).not.toContain("<a ");
    expect(corpusBoundary(null)).toContain("not loaded");
    expect(corpusBoundary(undefined)).not.toContain("not loaded");
  });
});

describe("first screen: what the page is for (REQ-US-001, REQ-UI-004)", () => {
  it("says in plain words what can be asked, without a technical term", () => {
    const out = renderToString(
      <>
        <Lead />
        <Topics corpus={config.corpus} />
      </>,
    );
    expect(out).toContain(HEADLINE);
    for (const topic of ["Radio frequencies", "Countries", "Standards", "ITU and the IETF"]) {
      expect(out).toContain(`<dt>${topic}</dt>`);
    }
    expect(out).toContain("3300\u20133800 MHz");
    expect(out).toContain("Covers 20 ITU standards");
    expect(out).toContain("never a guess");
    expect(out).not.toMatch(/\bMCP\b|\bLLM\b|\bSSE\b|envelope|provenance|orchestrator|\btool\b/i);
    expect(renderToString(<Topics corpus={null} />)).toContain("a fixed set of ITU standards");
  });

  it("lists the examples as questions, the cross-domain one first", () => {
    const shuffled = [...config.hero_prompts].reverse();
    expect(orderPrompts(shuffled)[0]?.is_hero).toBe(true);
    const out = renderToString(<Examples prompts={shuffled} disabled={false} activePromptId={null} compact={false} onRun={noop} />);
    expect(out).toContain("Or try an example");
    expect(out.indexOf("Where do Kenya and Morocco stand on 5G?")).toBeLessThan(
      out.indexOf("What does footnote 5.430A of the Radio Regulations require?"),
    );
    expect((out.match(/<button/g) ?? []).length).toBe(3);
    expect(out).toContain("example__about");
    const compact = renderToString(<Examples prompts={shuffled} disabled={true} activePromptId="hero-5g-midband" compact={true} onRun={noop} />);
    expect(compact).not.toContain("example__about");
    expect(compact).toContain('aria-current="true"');
    expect((compact.match(/<button[^>]* disabled/g) ?? []).length).toBe(3);
  });

  it("shows one question box with the legal notice and the configured limit", () => {
    const out = askHtml();
    expect((out.match(/<textarea/g) ?? []).length).toBe(1);
    expect(out).toContain('maxlength="2000"');
    expect(out).toContain("Ask about a frequency band, a country or a standard");
    expect(out).toContain("Only the verbatim treaty text and official ITU publications have legal force.");
    expect(out).toContain("do not enter personal or confidential data");
    expect(out).toMatch(/<button[^>]*type="submit"[^>]*disabled[^>]*>Ask<\/button>/);
    expect(askHtml(config, true)).toContain("Ask another question");
    expect(askHtml(config, false, 12)).toContain("Too many questions in a short time. You can ask again in 12 s.");
  });

  it("says that the day's questions are used up, with the wait and without a number of questions", () => {
    const out = askHtml(config, true, 5 * 3600 + 10 * 60, true);
    expect(out).toContain("You have used all of today\u2019s questions. You can ask again in 5 h 10 min.");
    expect(out).not.toContain("Too many questions in a short time");
    // The limit itself is not shown anywhere on the page, before or after it is reached.
    expect(askHtml()).not.toMatch(/per day|a day|daily/i);
    expect(out).not.toMatch(/\b10 questions\b/);
    const failed = turnReducer(turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId: null }), {
      type: "turn/failed",
      code: "DAILY_LIMIT_REACHED",
      message: "You have used all of today's questions.",
      retryAfterS: 86_400,
    });
    const answer = answerHtml(failed, { retryInS: 86_400 });
    expect(answer).toContain("You have used all of today's questions.");
    expect(answer).toContain("You can ask again in 24 h.");
  });

  it("says so in the question box when live answers are off", () => {
    const out = askHtml(mockConfig(true));
    expect(out).toContain("Live answers are switched off right now: the daily budget for live answers is used up.");
    expect(out).toContain("The examples still work and play a recorded answer.");
  });
});

describe("Answer", () => {
  const turn = playTurn("hero-5g-midband");
  const sources = sourcesOf(turn);

  it("shows the example as the title and numbers each citation in reading order", () => {
    const out = answerHtml(turn);
    expect(out).toContain("Where do Kenya and Morocco stand on 5G?</h2>");
    expect(out).toContain("Asked as: p");
    expect(sources[0]?.anchor).toBe("IT_NET_USER:KEN:2024");
    expect(out).toContain(`aria-label="Source 1: ${sources[0]?.label}"`);
    expect(sources.map((source) => source.n)).toEqual(sources.map((_, index) => index + 1));
    expect((out.match(/class="cite"/g) ?? []).length).toBeGreaterThanOrEqual(sources.length);
    // The raw anchor syntax never reaches the reader.
    expect(out).not.toContain("[[");
  });

  it("marks a reference that no record backs, in words and not by colour alone", () => {
    const out = answerHtml(turn);
    expect(sources.some((source) => source.anchor === "RR 5.433A")).toBe(false);
    expect(out).toMatch(/class="cite cite--warn"[^>]*>.*?Unverified reference RR 5\.433A/s);
    expect(out).toContain("Part of the draft answer was removed.");
    expect(out).toContain("References that match no record:");
    expect(out).not.toContain(REPLAY_NOTE);
  });

  it("lists every source with a readable name, its origin and its official record", () => {
    const out = answerHtml(turn);
    expect((out.match(/class="source"/g) ?? []).length).toBe(sources.length);
    expect(out).toContain("Radio Regulations, footnote 5.430A");
    expect(out).toContain("ITU Radio Regulations, edition of 2024");
    expect(out).toContain("Liaison statement 2304");
    expect(out).toContain("Individuals using the Internet: Kenya, 2024");
    expect(out).toContain("Official record");
    expect(out).not.toContain('<p class="source__actions"></p>');
    for (const link of [...out.matchAll(/<a [^>]*>/g)].map((match) => match[0])) {
      expect(link).toMatch(/href="https:\/\//);
      expect(link).toContain('target="_blank"');
      expect(link).toContain('rel="noopener noreferrer"');
    }
    // The technical actions appear only when the visitor switched the technical view on.
    expect(out).not.toContain("Show the lookup");
    const withHood = answerHtml(turn, { hood: true });
    expect(withHood).toContain("Show the lookup");
    expect(withHood).toContain("Show in the reference check");
  });

  it("says when an answer is a recording, when it was captured and why", () => {
    const out = answerHtml(playTurn("hero-5g-midband", "DAILY_BUDGET_EXHAUSTED"));
    expect(out).toContain(REPLAY_NOTE);
    expect(out).toContain("It was captured on 2026-12-28 16:40 UTC.");
    expect(out).toContain("Live answers are off because the daily budget for live answers is used up.");
  });

  it("describes each lookup in plain words while the answer is being prepared", () => {
    const start: GatewayEvent = {
      type: "tool_start", seq: 0, t_ms: 0, call_id: "c1", tool: "resolve_rr_footnote", suite: "B", arguments: { footnote_ids: ["5.430A"] }, initiated_by: "llm",
    };
    const started = turnReducer(initialTurnState, { type: "turn/started", prompt: "What does 5.430A say?", promptId: null });
    expect(answerHtml(started)).toContain("Sending the question");
    const running = turnReducer(started, { type: "turn/events", events: [start] });
    const out = answerHtml(running);
    expect(out).toContain("What does 5.430A say?</h2>");
    expect(out).not.toContain("Asked as:");
    expect(out).toContain(toolAction("resolve_rr_footnote"));
    expect(out).toContain(", in progress");
    expect(out).not.toContain("resolve_rr_footnote");
    expect(toolAction("some_new_tool")).toBe("Running some_new_tool");
  });

  it("shows a readable error with its code and never a stack trace", () => {
    const failed = turnReducer(turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId: null }), {
      type: "turn/failed",
      code: "RATE_LIMITED",
      message: "Rate limit reached.",
      retryAfterS: 20,
    });
    const out = answerHtml(failed, { retryInS: 20 });
    expect(out).toContain('role="alert"');
    expect(out).toContain("Rate limit reached.");
    expect(out).toContain("You can ask again in 20 s.");
    expect(out).toContain("RATE_LIMITED");
    expect(summaryLine(failed)).toBe("The answer did not finish.");
  });

  it("sums the turn up in one line", () => {
    expect(summaryLine(turn)).toMatch(/^Answered from 7 lookups in [\d.]+ s\.$/);
    expect(summaryLine(initialTurnState)).toBe("");
    expect(summaryLine(turnReducer(turn, { type: "turn/stopped" }))).toBe(summaryLine(turn));
  });
});

describe("UnderTheHood", () => {
  const turn = playTurn("hero-5g-midband");
  const out = hoodHtml(turn, "call-2", "IETF-LS-2304");

  it("explains the three steps in order", () => {
    const steps = ["A language model read the question", "The gateway ran 7 lookups", "The gateway checked every citation"];
    const positions = steps.map((step) => out.indexOf(step));
    expect(positions.every((position) => position >= 0)).toBe(true);
    expect([...positions].sort((a, b) => a - b)).toEqual(positions);
    expect(out).toContain("one of its 13 read-only lookups (MCP tools)");
    expect(out).toContain("7 of 7 finished");
  });

  it("labels every status with text, not colour alone", () => {
    for (const label of ["Expired copy", "Local copy", "Fetched live", "Exact match", "Not found", "Shortened: 14 available"]) {
      expect(out).toContain(label);
    }
    expect(out).toContain("10.2 s");
    expect(out).toContain("9 ms");
  });

  it("names each lookup in plain words next to its tool name", () => {
    for (const call of turn.toolCalls) {
      expect(out).toContain(toolAction(call.tool));
      expect(out).toContain(`<span class="lookup__tool mono">${call.tool}</span>`);
    }
  });

  it("links official sources with rel and target, and nothing else", () => {
    const links = [...out.matchAll(/<a [^>]*>/g)].map((match) => match[0]);
    expect(links.length).toBeGreaterThan(0);
    for (const link of links) {
      expect(link).toMatch(/href="https:\/\/(datatracker\.ietf\.org|data360api\.worldbank\.org|www\.itu\.int)\//);
      expect(link).toContain('target="_blank"');
      expect(link).toContain('rel="noopener noreferrer"');
    }
  });

  it("highlights the cited record in the selected lookup and offers the reference check for documents", () => {
    expect(out).toMatch(/class="anchor anchor--highlighted">.*IETF-LS-2304/s);
    expect(out).toContain("Show in the reference check");
    expect(out).toContain("Reference check: do these standards cite outdated documents?");
  });

  it("shows a running state for a lookup without a result while the turn is active", () => {
    const start: GatewayEvent = {
      type: "tool_start", seq: 0, t_ms: 0, call_id: "c1", tool: "resolve_rr_footnote", suite: "B", arguments: { footnote_ids: ["5.430A"] }, initiated_by: "llm",
    };
    const running = turnReducer(turnReducer(initialTurnState, { type: "turn/started", prompt: "p", promptId: null }), { type: "turn/events", events: [start] });
    expect(hoodHtml(running)).toContain("Running");
    expect(hoodHtml(running)).toContain("This step runs once the answer is written.");
    const stopped = hoodHtml(turnReducer(running, { type: "turn/stopped" }));
    expect(stopped).toContain("No result received");
    expect(stopped).toContain("The check did not run, because the answer did not finish.");
    expect(hoodHtml(running)).not.toContain("Reference check:");
  });
});

describe("ReferenceCheck (REQ-US-004)", () => {
  const graph = mockGraph(HERO_SEEDS);
  const out = renderToString(<ReferenceCheck graph={graph} selected={null} revealToken={0} />);

  it("says what the check is, what it covers and what it found", () => {
    expect(out).toContain("Reference check: do these standards cite outdated documents?");
    expect(out).toContain(`This check covers ${graph.summary.edges} citations between ${graph.summary.nodes} documents.`);
    expect(out).toMatch(/role="img" aria-label="Of \d+ citations: [^"]+\."/);
    expect(out).not.toContain("<svg class=\"graph");
    expect(out).not.toContain("<canvas");
  });

  it("gives every finding a text verdict under the document that makes the citation", () => {
    const findings = graph.edges.filter((edge) => edge.conflict !== null);
    expect(findings.length).toBeGreaterThan(0);
    for (const edge of findings) {
      expect(out).toContain(`data-edge="${edge.id}"`);
    }
    for (const label of ["Replaced edition", "Inconsistent edition", "Not matched"]) {
      expect(out).toContain(label);
    }
    for (const source of new Set(findings.map((edge) => edge.source))) {
      expect(out).toContain(`data-doc="${source}"`);
    }
    expect(out).toMatch(/\d+ up-to-date citations?/);
  });
});

describe("Banners (REQ-UI-006)", () => {
  it("names the degraded source in a polite live region that exists even when empty", () => {
    const empty = renderToString(<Banners banners={[]} onDismiss={noop} />);
    expect(empty).toContain('aria-live="polite"');
    const out = renderToString(
      <Banners
        banners={[{ id: "IETF_DATATRACKER_V1:STALE_FALLBACK", level: "warning", source: "IETF_DATATRACKER_V1", code: "STALE_FALLBACK", message: "Timed out." }]}
        onDismiss={noop}
      />,
    );
    expect(out).toContain("Source problem:");
    expect(out).toContain("IETF Datatracker API v1.");
    expect(out).toContain("Timed out.");
  });
});

describe("small helpers", () => {
  it("tokenizes JSON without losing a character", () => {
    const json = prettyJson({ key: "va\"lue: 1", n: -1.5e3, ok: true, none: null, list: [1, "two"] });
    const tokens = tokenizeJson(json);
    expect(tokens.map((token) => token.text).join("")).toBe(json);
    expect(tokens.filter((token) => token.kind === "key").map((token) => token.text)).toEqual(['"key"', '"n"', '"ok"', '"none"', '"list"']);
    expect(tokens.filter((token) => token.kind === "literal").map((token) => token.text)).toEqual(["true", "null"]);
    expect(tokens.find((token) => token.kind === "string")?.text).toBe('"va\\"lue: 1"');
  });

  it("formats values for display", () => {
    expect(formatUtc("2026-12-29T10:15:00Z")).toBe("2026-12-29 10:15 UTC");
    expect(formatUtc("Edition of 2024")).toBe("Edition of 2024");
    expect(formatUtc(null)).toBe("unknown");
    expect(formatBytes(900)).toBe("900 B");
    expect(formatBytes(16384)).toBe("16.0 KB");
    expect(formatLatency(412.4)).toBe("412 ms");
    expect(formatLatency(10184)).toBe("10.2 s");
    expect(formatBand(3300, 3800)).toBe("3300\u20133800 MHz");
    expect(sourceName("WB_DATA360_ITU_DH")).toContain("World Bank Data360");
    expect(sourceName("SOMETHING_NEW")).toBe("SOMETHING_NEW");
    expect(replayReason("NO_API_KEY")).toBe("no language model is connected");
    expect(replayReason("SOMETHING_NEW")).toBe("the language model is not available");
    expect(formatDuration(5630)).toBe("5.6 s");
    expect(formatDuration(400)).toBe("less than a second");
    expect(formatWait(20)).toBe("20 s");
    expect(formatWait(61)).toBe("2 min");
    expect(formatWait(3600)).toBe("1 h");
    expect(formatWait(3601)).toBe("1 h 1 min");
    expect(formatWait(86_399)).toBe("24 h");
    expect(plainSourceName("ITU_RR_2024")).toBe("ITU Radio Regulations, edition of 2024");
    expect(plainSourceName(null)).toBeNull();
    expect(secondsUntil(null, 0)).toBe(0);
    expect(secondsUntil(20_500, 1_000)).toBe(20);
    expect(secondsUntil(500, 1_000)).toBe(0);
  });
});

describe("mock fixtures follow the contract", () => {
  it("offers three hero prompts, one of them cross-suite, and 13 read-only tools", () => {
    expect(config.hero_prompts).toHaveLength(3);
    expect(config.hero_prompts.filter((prompt) => prompt.is_hero && prompt.suites.join("") === "ABC")).toHaveLength(1);
    expect(mockToolCatalog.tools).toHaveLength(13);
    expect(mockToolCatalog.tools.every((tool) => tool.annotations.readOnlyHint && !tool.annotations.destructiveHint)).toBe(true);
    expect(mockToolCatalog.tools.map((tool) => tool.suite).join("")).toBe("AAAAABBBBCCCC");
  });

  it("builds a consistent graph", () => {
    const graph = mockGraph(HERO_SEEDS);
    const ids = new Set(graph.nodes.map((node) => node.id));
    expect(graph.edges.every((edge) => ids.has(edge.source) && ids.has(edge.target))).toBe(true);
    expect(graph.summary.nodes).toBe(graph.nodes.length);
    expect(graph.summary.edges).toBe(graph.edges.length);
    expect(new Set(graph.edges.map((edge) => edge.id)).size).toBe(graph.edges.length);
    expect(graph.nodes.filter((node) => node.is_seed).map((node) => node.id)).toEqual([...HERO_SEEDS]);
  });
});
