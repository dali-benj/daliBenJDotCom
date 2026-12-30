/**
 * Vite middleware that implements the WEB API CONTRACT with illustrative fixtures, for `npm run dev`
 * and `npm run preview` only. It is not part of the production bundle: `vite build` never imports it
 * into client code, and the real API is served by the FastAPI web app.
 *
 * Environment switches:
 *   MOCK_LLM=down        api/config reports the LLM as unavailable and every turn is a CACHED_REPLAY
 *   MOCK_DELAY_SCALE=0.2 multiplies the delays between SSE events (0 = no delay)
 *   MOCK_FAIL=config     api/config answers HTTP 503 (exercises the retry screen)
 * Prompt triggers (free-text prompts): "mock:429", "mock:error", "mock:drop", "mock:replay".
 */

import type { IncomingMessage, ServerResponse } from "node:http";

import type { Connect, Plugin } from "vite";

import type { ChatRequest, GraphResponse } from "../src/api/types";
import { DEFAULT_SEEDS, mockConfig, mockGraph, mockToolCatalog } from "./illustrative-fixtures.ts";
import { encodeSse, scriptFor } from "./illustrative-turns.ts";

/** The policy the production web app sends. Applied in preview so the built bundle is exercised under it. */
export const PRODUCTION_CSP =
  "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; font-src 'self'; script-src 'self'";

const MAX_BODY_BYTES = 64 * 1024;

function sendJson(res: ServerResponse, status: number, body: unknown, headers: Record<string, string> = {}): void {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store", ...headers });
  res.end(JSON.stringify(body));
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    req.on("data", (chunk: Buffer) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error("body too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf-8")));
    req.on("error", reject);
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseChatRequest(raw: string): ChatRequest | null {
  try {
    const body = JSON.parse(raw) as Partial<ChatRequest>;
    if (typeof body.prompt !== "string" || body.prompt.trim() === "" || typeof body.session_id !== "string") {
      return null;
    }
    return {
      prompt: body.prompt,
      prompt_id: typeof body.prompt_id === "string" ? body.prompt_id : null,
      session_id: body.session_id,
      force_replay: body.force_replay === true,
    };
  } catch {
    return null;
  }
}

async function handleChat(req: IncomingMessage, res: ServerResponse, llmDown: boolean, delayScale: number): Promise<void> {
  const request = parseChatRequest(await readBody(req));
  if (request === null) {
    sendJson(res, 422, { error: { code: "VALIDATION_ERROR", message: "prompt and session_id are required." } });
    return;
  }
  if (request.prompt.includes("mock:429")) {
    sendJson(res, 429, { error: { code: "RATE_LIMITED", message: "Rate limit reached: 10 chat turns per minute." } }, { "Retry-After": "20" });
    return;
  }
  const replay = llmDown
    ? "DAILY_BUDGET_EXHAUSTED"
    : request.force_replay || request.prompt.includes("mock:replay")
      ? "REQUESTED"
      : null;
  const turn = scriptFor({
    prompt: request.prompt,
    promptId: request.prompt.includes("mock:replay") ? "hero-5g-midband" : request.prompt_id,
    replay,
  });

  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
  });
  let closed = false;
  res.on("close", () => {
    closed = true;
  });
  const started = Date.now();
  for (const [seq, event] of turn.events.entries()) {
    await sleep(event.delayMs * delayScale);
    if (closed) {
      return;
    }
    res.write(encodeSse(event, seq, Date.now() - started));
  }
  if (turn.dropConnection) {
    res.destroy();
    return;
  }
  res.end();
}

function handleGraph(url: URL, res: ServerResponse): void {
  const requested = (url.searchParams.get("doc_ids") ?? "")
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  const graph = mockGraph(requested.length > 0 ? requested : DEFAULT_SEEDS);
  const body: GraphResponse = {
    graph,
    envelope: {
      data: JSON.parse(JSON.stringify(graph)),
      truncated: false,
      total_available: graph.nodes.length,
      provenance: {
        source_system: "ITU_STANDARDS_GRAPH",
        document_or_endpoint: `subgraph of ${graph.seed_doc_ids.length} seed documents, depth 1`,
        edition_or_fetched_utc: "Statuses checked 2026-12-29",
        exact_anchors: graph.edges.map((edge) => edge.anchor),
        cache_status: "LOCAL_CORPUS",
        verification_status: graph.nodes.length > 0 ? "VERIFIED_EXACT" : "NOT_FOUND",
      },
      notices: [],
      error: null,
    },
  };
  sendJson(res, 200, body);
}

function createHandler(base: string, withCsp: boolean): Connect.NextHandleFunction {
  const llmDown = process.env.MOCK_LLM === "down";
  const failConfig = process.env.MOCK_FAIL === "config";
  const rawScale = Number(process.env.MOCK_DELAY_SCALE ?? "1");
  const delayScale = Number.isFinite(rawScale) && rawScale >= 0 ? rawScale : 1;

  return (req, res, next) => {
    if (withCsp) {
      res.setHeader("Content-Security-Policy", PRODUCTION_CSP);
    }
    const url = new URL(req.url ?? "/", "http://mock.invalid");
    const path = url.pathname.startsWith(base) ? url.pathname.slice(base.length) : url.pathname.replace(/^\//, "");
    const route = `${req.method ?? "GET"} ${path}`;

    switch (route) {
      case "GET api/config":
        if (failConfig) {
          sendJson(res, 503, { error: { code: "SERVICE_UNAVAILABLE", message: "The web app is starting. Try again shortly." } });
        } else {
          sendJson(res, 200, mockConfig(llmDown));
        }
        return;
      case "GET api/tools":
        sendJson(res, 200, mockToolCatalog);
        return;
      case "GET api/graph":
        handleGraph(url, res);
        return;
      case "GET health":
        sendJson(res, 200, {
          status: llmDown ? "degraded" : "ok",
          service: "web-app",
          mcp: { reachable: true, tools: mockToolCatalog.tools.length },
          llm: { available: !llmDown },
        });
        return;
      case "POST api/chat/stream":
        handleChat(req, res, llmDown, delayScale).catch(() => {
          if (!res.headersSent) {
            sendJson(res, 400, { error: { code: "BAD_REQUEST", message: "The request body could not be read." } });
          } else {
            res.end();
          }
        });
        return;
      default:
        next();
    }
  };
}

export function mockApiPlugin(base: string): Plugin {
  return {
    name: "one-itu-mock-api",
    configureServer(server) {
      server.middlewares.use(createHandler(base, false));
    },
    configurePreviewServer(server) {
      server.middlewares.use(createHandler(base, true));
    },
  };
}
