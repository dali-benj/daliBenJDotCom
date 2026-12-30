# One-ITU Intelligence Gateway

A read-only MCP server that gives AI agents cited access to three kinds of public ITU information, plus a web playground that shows the tool calls live.

**Unofficial.** This is an independent proof of concept. It is not affiliated with or endorsed by the International Telecommunication Union. Its outputs are informational, not legal or regulatory advice.

Specification: [SRS](../docs/ask-itu/SRS%20-%20One-ITU%20Intelligence%20Gateway%20(ISO_IEC_IEEE%2029148_2018).md) and [SAD](../docs/ask-itu/SAD%20-%20One-ITU%20Intelligence%20Gateway%20(ISO_IEC_IEEE%2042010_2022).md).

## What it does

13 tools in 3 suites. Every tool is read-only and returns the same envelope: `data`, `provenance` (source system, source URL, retrieval time, cache status, verification status), `truncated`, `total_available`, `notices`, `error`.

| Suite | Tool | Source |
|---|---|---|
| A: live data | `search_ict_indicators` | ITU ICT indicators |
| A | `get_country_indicator_series` | ITU ICT indicators |
| A | `compare_countries_connectivity` | ITU ICT indicators |
| A | `get_indicator_methodology` | ITU ICT indicators |
| A | `search_itu_liaison_statements` | IETF Datatracker |
| B: Radio Regulations | `lookup_rr_article_allocation` | RR 2024, Article 5, 3 300 to 3 800 MHz |
| B | `resolve_rr_footnote` | 27 footnotes of that slice, verbatim |
| B | `search_rr_clauses` | Full-text search over the footnotes |
| B | `explain_clause_with_anchors` | Footnote with cross-references and the rows that carry it |
| C: conflict mapper | `trace_normative_refs` | Citation graph of 20 ITU-R and ITU-T documents |
| C | `detect_standard_conflicts` | Superseded references, version drift, unresolved references |
| C | `compare_term_definitions` | Definitions of one term across Recommendations |
| C | `get_conflict_subgraph` | Graph JSON for the playground |

The web playground is one page built around a question box. A visitor types a question, or picks one of 3 examples, and gets an answer in which every fact carries a number that points to a list of sources with links to the official records. The switch "Show what happened under the hood" adds the technical view: the 3 steps of the turn, each MCP tool call with its full response, and a reference check that lists which standards cite a replaced edition (see deviation 10). The playground reaches the tools only as an MCP client, the same way an external agent does.

## Architecture

```
browser ── HTTPS ── reverse proxy (/portfolio/ask-itu)
                     ├─ /mcp*  → mcp-server  (127.0.0.1:18001)  ── corpus.db (read-only)
                     │                                           ── runtime.db (cache, audit log)
                     │                                           ── upstream APIs (allowlist)
                     └─ /*     → web-app     (127.0.0.1:18000)  ── MCP client → mcp-server
                                                                 ── LLM provider (optional)
```

| Folder | Content |
|---|---|
| `src/one_itu_common` | Settings, SQLite access, ASGI middleware (prefix strip, rate limit, security headers) |
| `src/mcp_server` | Governance layer (`governance.py`), HTTP app, the 3 suites, upstream clients |
| `src/web_app` | FastAPI orchestrator: MCP client, SSE stream, citation validator, replays, LLM adapter |
| `src/ingest` | Offline CLI that parses the PDFs and builds `data/corpus.db` |
| `frontend` | Vite + TypeScript + Preact single-page app |
| `docker`, `deploy` | Dockerfile, proxy snippets for Caddy and nginx |
| `tests` | pytest suite with recorded upstream fixtures |

Design points:

1. **One governance choke point.** `GovernedMCPServer` wraps every tool call: it forces the read-only annotation, rejects unknown arguments, maps every failure to a structured error, truncates results to 16 KB and writes an anonymised audit row.
2. **Two SQLite files.** `corpus.db` is opened read-only and immutable. `runtime.db` holds the API cache, the audit log and LLM usage, in WAL mode.
3. **Two MCP protocol versions on one endpoint.** `/mcp` answers 2026-07-28 and 2025-11-25 clients, stateless, over Streamable HTTP. A stdio entry point exists for local clients.
4. **Citation lock.** The playground checks each model answer against the tool results of the same turn. It removes sentences whose only anchors are invented, and flags figures that the cited result does not contain. The 6 rules are listed at the top of `src/web_app/citations.py`.
5. **Two LLM providers, both optional.** `src/web_app/claude_adapter.py` uses the Claude API through the official Anthropic SDK. `src/web_app/llm_adapter.py` uses any OpenAI-compatible endpoint. The orchestrator sees one `ChatModel` interface.
6. **Works without an LLM key.** The 3 preloaded prompts replay recorded real tool calls. Free-form questions return a notice that the hosted model is not configured.

## Run it locally

Requirements: Python 3.11 or newer with [uv](https://docs.astral.sh/uv/), Node 24 for the frontend.

```sh
uv sync                              # Python dependencies
(cd frontend && npm ci && npm run build)

# terminal 1: MCP server on 127.0.0.1:8001
uv run python -m mcp_server http

# terminal 2: web playground on 127.0.0.1:8000
ONE_ITU_STATIC_DIR=$PWD/frontend/dist uv run python -m web_app
```

Open `http://127.0.0.1:8000/portfolio/ask-itu/`.

Connect an MCP client:

- HTTP: `http://127.0.0.1:8001/mcp`
- stdio: `uv run python -m mcp_server stdio`

## Tests

```sh
uv run pytest                 # backend
uv run pytest -m live         # also calls the real upstream APIs
uv run ruff check src tests
(cd frontend && npm run typecheck && npm test && npm run build && npm run check:dist)
```

## Build the corpus

`data/corpus.db` is built offline from ITU PDFs. Neither the PDFs nor `corpus.db` are in git (see "Licence of the source texts"). Build the file with the commands below, or copy an existing `corpus.db` to `data/` on the server before `docker compose up`.

```sh
uv sync --extra ingest
uv run python -m ingest.fetch_corpus     # downloads the PDFs listed in corpus_manifest.yaml, checks SHA-256
uv run one-itu-ingest                    # parses, writes data/corpus.db, verifies it
uv run one-itu-ingest --check            # verifies an existing corpus.db
```

The build is repeatable: the same PDFs give the same content hash. The last build report is in `data/corpus_build_report.md`.

## Deploy with Docker

```sh
cp .env.example .env          # set ONE_ITU_AUDIT_SALT; LLM_* is optional
docker compose up -d --build
# or, to take CLAUDE_API_KEY from the main site's secret file without copying it:
docker compose --env-file ../secret.env up -d --build
curl http://127.0.0.1:18001/health
curl http://127.0.0.1:18000/health
```

Then add the routes to the reverse proxy of the site:

- Caddy: paste `deploy/Caddyfile.snippet` into the site block.
- nginx: paste `deploy/nginx.snippet.conf` into the server block.

On dalibenj.com the reverse proxy is the nginx container of the main site, and Cloudflare is in front of it. The routes are in `nginx/nginx.conf` at the repository root. Three points differ from the snippet:

1. nginx takes the visitor address and scheme from Cloudflare's headers, and only for requests that come from Cloudflare's address ranges. The rate limits are per visitor address.
2. The container names are resolved per request. If the gateway is down, only `/portfolio/ask-itu` answers 502.
3. The nginx container joins the network `one_itu_net`. On the server this is declared in `docker-compose.override.yml` (not in git).

On the server the settings and the LLM key are in `~/one-itu.env`, outside the repository, because the Django container mounts the repository. `deploy.sh` at the repository root starts the gateway with that file.

`--env-file` only feeds the `${...}` placeholders of `docker-compose.yml`. The web-app container receives the LLM key and no other variable of that file; the mcp-server container receives no key. With `--env-file`, compose does not read `.env`, so pass both files if both exist (`--env-file .env --env-file ../secret.env`).

Both containers run as uid 10001 with a read-only root filesystem, no capabilities and a memory limit. The ports are published on 127.0.0.1 only.

Main settings (all in `.env.example`):

| Variable | Purpose |
|---|---|
| `ONE_ITU_AUDIT_SALT` | Secret salt for the session hash in the audit log. Set it. |
| `LLM_API_KEY` (or `CLAUDE_API_KEY`) | Key for free-form questions. Optional. With no `LLM_BASE_URL`, the Claude API is used. |
| `LLM_MODEL`, `LLM_EFFORT` | Claude model (default `claude-sonnet-5-6`) and effort (default `medium`). |
| `LLM_PROVIDER`, `LLM_BASE_URL` | `openai` plus a base URL selects an OpenAI-compatible provider instead. |
| `LLM_DAILY_TOKEN_BUDGET`, `LLM_DAILY_USD_CAP` | Daily spending ceiling. |
| `CHAT_TURNS_PER_MINUTE`, `MCP_REQUESTS_PER_MINUTE` | Per-address rate limits (10 and 30). |
| `CHAT_TURNS_PER_DAY` | Questions per address over the last 24 hours (10). `0` switches it off. The page does not show the number. |
| `ONE_ITU_ICT_SOURCE` | `auto`, `datahub` or `data360`. See deviation 1. |
| `PUBLIC_BASE_URL`, `MCP_ALLOWED_HOSTS`, `MCP_ALLOWED_ORIGINS` | Public address and Host/Origin validation. |

## LLM provider

With a Claude key, the playground answers free-form questions live. The model calls the MCP tools in a loop (at most 6 rounds), writes an answer with `[[anchor]]` citations, and the validator checks it before any text reaches the browser.

- **Model:** `claude-sonnet-5-6` by default, chosen from the comparison below. `LLM_MODEL` selects another model. `claude-opus-5-6` requires 30-day data retention on the Anthropic account.
- **Model comparison**, same 4 questions (3 simple, 1 hero prompt), medium effort, 2026-12-29. "Removed" counts sentences the citation validator deleted from the final answer because they had no supporting anchor:

  | Model | Turns | Turns with removals | Sentences removed | Simple question | Hero prompt | Cost per 4 turns, list price |
  |---|---|---|---|---|---|---|
  | `claude-opus-5-6` | 5 | 0 | 0 | 6 to 14 s | 39 s | at most USD 0.93 |
  | `claude-sonnet-5-6` | 8 | 1 | 1 | 5 to 11 s | 30 to 38 s | at most USD 0.50 |
  | `claude-haiku-5-5` | 8 | 5 | 13 | 6 to 18 s | 30 to 32 s | at most USD 0.03 |

  The Opus turns ran before a validator fix (quoted passages are now one statement); the Sonnet and Haiku rows are from after it. Haiku often leaves quotes, lead-in sentences and counts without an anchor, so its answers show removal markers.

  After that comparison, 2 more validator rules and 1 system prompt sentence were added for cases seen with Sonnet: the header row of a table follows the heading rule, and a sentence that ends with a colon is covered by the fully cited list or table it introduces. In 6 Sonnet turns after these changes (one question 3 times, the other 3 once), 1 turn had a removal (1 sentence, a list introduction that ended with a full stop).
- **Thinking** is always on for these models. `LLM_EFFORT` sets its depth.
- **Refusals:** the request enables server-side fallbacks, so a safety refusal is first retried by the API on a fallback model. If that also declines, the visitor sees a notice.
- **Cost, measured on 2026-12-29 with `claude-sonnet-5-6` at medium effort:** 18,000 to 69,000 input tokens and 400 to 1,700 output tokens for a simple question (5 to 11 s), 77,000 to 114,000 and 3,300 to 6,100 for the 3-suite hero prompt (30 to 38 s). At list price that is at most USD 0.04 to 0.15 per simple question and USD 0.29 for the hero prompt. The budget counts cached input at full price, so real cost is lower.
- **Ceiling:** `LLM_DAILY_USD_CAP` (default 5.0) uses the list price of the Claude model unless `LLM_USD_PER_MTOK_INPUT` and `_OUTPUT` are set. When the ceiling is reached, turns fall back to cached replays.
- **Privacy:** when a model is configured, the page tells visitors that typed questions go to an external language model service.

## Limits enforced

| Limit | Value | Where |
|---|---|---|
| MCP requests per address | 30 per minute | `MCP_REQUESTS_PER_MINUTE` |
| Chat turns per address | 10 per minute | `CHAT_TURNS_PER_MINUTE` |
| Chat turns per address | 10 per 24 hours, counted in memory (a restart resets the count) | `CHAT_TURNS_PER_DAY` |
| Config, tools and health calls per address | 120 per minute | web app |
| Open chat streams, all modes | 50, then HTTP 503 with `Retry-After` | web app |
| Concurrent turns that use the LLM | 10 | web app |
| Tool result size | 16 KB, with `truncated` and `total_available` | governance layer |
| LLM spending | Daily token budget and USD cap, checked before every model call | `LLM_DAILY_TOKEN_BUDGET`, `LLM_DAILY_USD_CAP` |
| Upstream requests per host | 90 per minute | `ONE_ITU_UPSTREAM_REQUESTS_PER_MINUTE` |
| Upstream cache size | 64 MB, oldest entries evicted | `ONE_ITU_CACHE_MAX_BYTES` |

The per-address limits apply to requests that arrive through the reverse proxy. The key is the last `X-Forwarded-For` entry, which the proxy writes. If a CDN sits in front of the proxy, configure the proxy to pass the real client address.

## Verification status

Checked on the development machine on 2026-12-29:

1. Backend tests: 1522 passed, 4 skipped (the 4 call live upstream APIs). Lint clean.
2. Frontend: type check, 167 unit tests, build, bundle check (36.6 KB of JS and CSS, gzipped), contrast check (52 colour pairs, 0 below WCAG 2.1 AA).
3. Real MCP client (`mcp` SDK): 13 read-only tools listed and called on both protocol versions, directly and through Caddy and nginx test proxies that use the shipped snippets.
4. About 420 real tool calls with normal and hostile inputs. All 27 footnotes match `corpus.db` character for character. The conflict results match the 9 normative and 5 informative superseded references found by SQL.
5. Docker: both containers healthy, uid 10001, read-only root filesystem, `corpus.db` not writable, about 145 MiB of memory in total.
6. Through the proxies: sub-path routing, security headers, unbuffered SSE (first chunk after 2 ms), rate limits (a forged `X-Forwarded-For` does not skip them), a repeated path prefix returns 404.
7. Latency: p95 from 3 ms to 12 ms per tool call on cached or local data. 10 parallel sessions answered, first chunk within 12 ms.
8. Headless Chromium, after the redesign of the page (deviation 10): screenshots reviewed at 1440x900 and 390x844 with the mock API (first screen, progress, answer, sources, technical view, reference check), no console error and no horizontal overflow. On the page served by Docker at 1440x900: 1 live question (4 of 4 citations matched, 4 links to official records, reference check shown), both dialogs open and close with Escape and return focus, keyboard order checked, no console error. The 68-check script that ran on the earlier 3-pane page was not ported and not rerun.
9. Requirement audit: 81 of 99 SRS and SAD items met, 16 partial, 0 not met, 2 not verifiable here. Most partial items were fixed after the audit and are not re-audited.
10. A fresh clone of the repository (2026-12-30): both images build; backend 1234 passed and 292 skipped (they need `data/corpus.db`, which is not in git); frontend 167 passed.
11. Deployment on dalibenj.com (2026-12-30), checked from outside through Cloudflare:
    - The page, the API and the bare-path redirect answer over HTTPS. The security headers are present.
    - 1 live question in headless Chromium: 2 of 2 citations matched, 2 links to official records.
    - A live answer streamed without buffering: lookup events after 1.4 s and 2.6 s, the answer after 12 s.
    - A real MCP client (`mcp` SDK) listed the 13 tools and called 2 of them.
    - 34 MCP requests from one machine arrived through 9 Cloudflare addresses and were counted as one visitor: 30 allowed, then HTTP 429. A request from another address was allowed at the same moment.
    - On the server: both containers healthy, uid 10001, read-only root filesystem. The LLM key is present only in the web-app container.
    - The main site answered HTTP 200 again 1.3 s after its nginx container was replaced.

Not checked:

1. The OpenAI-compatible LLM path against a real provider (fakes only). The Claude path was checked live: 3 adapter requests and 6 full turns (5 free-form, 1 hero prompt), all validated, 1 of them in Docker. `claude-sonnet-5-6` and `claude-haiku-5-5` were run on the same 4 questions (see "LLM provider"). The refusal path and the daily ceiling were not exercised live.
2. The ITU DataHub client against the live API (HTTP 403, see deviation 1).
3. On the real server: uptime, and `deploy.sh` with its new gateway step (the first deployment was done step by step, not with the script). Cloudflare terminates TLS and reaches the server over plain HTTP on port 80. Cloudflare does not redirect HTTP to HTTPS for this site: `http://dalibenj.com/portfolio/ask-itu/` answers over HTTP. Both are settings of the Cloudflare zone, not of this project.
5. Cloudflare Web Analytics: Cloudflare adds its beacon script to the page, and the page's Content-Security-Policy blocks it (one console error per visit, no effect on the page). The SAD allows no third-party host, so the policy was left as it is.
4. MCP Inspector and Claude Desktop as clients. Firefox, Safari and screen readers.

## Known limits

1. The citation validator does not look up years and small counts in the tool data. A wrong year next to a valid anchor can pass.
2. Usage of a model call that times out is not counted in the daily budget, because the provider reports none.
3. `UNRESOLVED_REFERENCE` is implemented and unit tested, but the corpus has 0 such cases.
4. The 2 pre-published texts (ITU-R M.2070 and M.2083 drafts) are not stored as editions.
5. Suite A repeats 2 failing requests per call during an upstream outage, except for DataHub, which is remembered as down for 15 minutes.

## Deviations from the specification

1. **ICT data source.** `api.datahub.itu.int` answered HTTP 403 to every request from the development machine. Suite A therefore has two providers: the ITU DataHub client (written from the documented contract, not verified against the live API) and the World Bank Data360 mirror of the same ITU dataset (`ITU_DH`, verified). `auto` tries DataHub first. The provenance block names the source that answered.
2. **IETF path.** The SRS path `/api/v1/liaison/liaisonstatement/` returns 404. The code uses `/api/v1/liaisons/liaisonstatement/`.
3. **Footnote 5.431B.** The SRS acceptance example expects it on Region 1, 3 400 to 3 600 MHz. In the RR 2024 PDF it is on Region 2 rows. Region 1 carries 5.430A and the band footnote 5.431. The corpus follows the PDF. The slice has 27 footnotes, not the 17 the SRS lists.
4. **Runtime volume.** `runtime.db` is in a named Docker volume, not a bind mount of `./data/runtime`, because the non-root container user cannot write a host-owned bind mount.
5. **Reverse proxy.** The SAD assumes Caddy. A snippet for nginx is provided as well.
6. **MCP SDK.** The server uses `mcp` 2.4.1 (`MCPServer`), not the older `FastMCP` class named in the SAD.
7. **HSTS.** The apps send `Strict-Transport-Security: max-age=31536000` without `includeSubDomains`. The SAD asks for `includeSubDomains`. It was removed before the first deployment (2026-12-30): the main site sends no HSTS header, and the clause would bind every subdomain of the host to HTTPS for one year in each browser that visited the page. To restore it, change the header in `src/one_itu_common/http_middleware.py`, in the proxy snippets and in `nginx/nginx.conf`.
8. **Outbound User-Agent.** The default is generic. Set `ONE_ITU_HTTP_USER_AGENT` to identify the deployment to the API operators.
9. **LLM adapter.** The SRS asks for an OpenAI-compatible adapter (REQ-SW-004). That adapter exists, and a native Claude provider was added next to it.
10. **Page layout (REQ-UI-002, REQ-UI-003).** The SRS asks for 3 panes shown side by side on a desktop screen (answer, tool trace, citation graph), tabs on a phone, and a pan-and-zoom node graph. The owner reviewed that page and asked for a product that a visitor without a background in AI can use. The page now has one column: the question box, the examples and the cited answer. The content of panes 2 and 3 is kept, behind the switch "Show what happened under the hood". The node graph is replaced by a reference check: one bar with the count of each finding, then every citing standard with its citations listed under it, each with a verdict in words ("Replaced edition", "Inconsistent edition", "Not matched", "Up to date") and the cited clause on demand. The reference check appears when a question triggers a standards lookup; it is no longer loaded at page start. The d3 libraries were removed. The colours, the two typefaces, the unofficial badge, the footer statement, the 3 one-click examples, the MCP connection dialog and the status notices follow the SAD as before.

## Licence of the source texts

ITU publications are free of charge for personal use, and ITU keeps the copyright. The PDFs are excluded from git. `data/corpus.db` is excluded from git for the same reason. The replay files and some test fixtures contain short verbatim extracts and are in the repository; whether to keep them public is a decision for the repository owner.

The folder `handoff/` (development notes and raw research dumps) is excluded from git and from the Docker build context. It contains e-mail addresses from public IETF records and page images of ITU texts.
