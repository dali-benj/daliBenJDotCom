# **Software Requirements Specification (SRS)**

# **One-ITU Intelligence Gateway (Live Data MCP Bridge, Radio Regulations Clause Translator & Cross-Standard Conflict Mapper)**

| Document Attribute | Value |
| :---- | :---- |
| **Document ID** | SRS-OITU-MCP-001 |
| **Version** | 1.11.1 |
| **Date** | December 29, 2026 |
| **Author** | Mohamed Ali Ben Jemaa |
| **Target Standard** | ISO/IEC/IEEE 29148:2018 (Clause 9.6 — Software Requirements Specification) |
| **Deployment Host** | sub-path https\://dalibenj.com/portfolio/ask-ituSubpath route https\://dalibenj.com/portfolio/ask-itu on self-hosted Linux VPS |
| **Status** | Draft for Implementation |

# **1\. Purpose**

This Software Requirements Specification (SRS) defines the functional, interface, data, performance, security, operational, and verification requirements for the One-ITU Intelligence Gateway (hereafter "the System"), Version 1.0.

The System unifies three complementary capabilities behind a single governed Model Context Protocol (MCP) server and a standalone web evaluation portal:

1. **Live Data MCP Bridge** (real-time ICT statistical indicators and telecom standards liaison telemetry).  
2. **Radio Regulations Clause Translator** (deterministic retrieval and citation-locked plain-language explanation of binding ITU Radio Regulations).  
3. **Cross-Standard Conflict Mapper** (directed normative reference graph detecting superseded citations and diverging technical definitions across ITU Recommendations).

Intended audiences include:

* The System developer and maintainer (for architecture, implementation, containerization, and VPS deployment).  
* Technical evaluators and hiring reviewers assessing enterprise agentic AI readiness, governance patterns, and operational delivery.  
* External AI engineers connecting MCP-compatible clients (e.g., Claude Desktop, VS Code, Microsoft Copilot Studio, or custom agent runtimes) to the public Streamable HTTP endpoint.

# **2\. Scope**

The System is a read-only, citation-locked agentic intelligence gateway and interactive demonstration web application deployed at the dedicated sub-path `https://dalibenj.com/portfolio/ask-itu`, visually and functionally self-contained with no navigation links back to the root dalibenj.com website.

## **2.1 In Scope**

* A Python-based MCP server supporting both local `stdio` transport and public remote **Streamable HTTP** transport at `/portfolio/ask-itu/portfolio/ask-itu/mcp`.  
* Live, normalized integration with public, unauthenticated REST APIs: the [ITU DataHub Public API v2](https://api.datahub.itu.int/v2) and the [IETF Datatracker Public API v1](https://datatracker.ietf.org/api/v1/).  
* An offline, reproducible PDF ingestion CLI (`ingest.py`) that parses public ITU Radio Regulations (2024 Edition) and public ITU-R / ITU-T Recommendations into a portable SQLite database with FTS5 indexing and a directed citation graph.  
* A bounded Version 1.0 vertical slice covering IMT / 5G mid-band spectrum sharing (Radio Regulations Article 5 allocations and footnotes for 3300–3800 MHz) and 15–20 interlinked public ITU-R M-series and ITU-T Y.3100-series Recommendations, including verifiable superseded cross-references.  
* A unified Governance and Provenance Envelope wrapped around every MCP tool output.  
* A standalone, zero-install web playground at the dedicated sub-path (`/portfolio/ask-itu`)https\://dalibenj.com/portfolio/ask-itu allowing non-technical and technical reviewers to execute preloaded compound queries, inspect raw MCP tool calls and provenance metadata, and explore an interactive normative conflict graph.  
* Containerized VPS deployment (Docker Compose) fronted by a reverse proxy providing automated TLS, rate limiting, and clean path-prefix routing isolation under `/portfolio/ask-itusubpath isolation under /portfolio/ask-itu`.

## **2.2 Out of Scope**

* Access to non-public, member-restricted, or TIES-authenticated ITU repositories.  
* Write operations, state mutations, or account management against any external ITU or IETF system.  
* Ingestion of the entire four-volume ITU Radio Regulations or the complete multi-thousand-document ITU-T archive in Version 1.0 (architecture shall remain extensible via the ingestion CLI).  
* Authoritative legal or regulatory counsel; outputs are informational research aids anchored to verbatim public texts.  
* Multi-tenant enterprise SSO/SAML authentication or high-availability multi-region clustering.

# **3\. Product Overview**

## **3.1 Product Perspective**

The System operates as an independent, self-contained web service and MCP gateway hosted on a single Debian Linux Virtual Private Server (VPS). It sits behind the VPS reverse proxy (e.g., Caddy) under the dedicated sub-path `/portfolio/ask-itu` within the existing `dalibenj.com` configuration, which terminates TLSdalibenj.com and routes traffic matching /portfolio/ask-itu\* to the System's containerized services without modifying or interfering with the main `dalibenj.com` site or unrelated services on the VPS.

**Logical System Context:**

* **Inbound Clients:**  
  * Web Browsers (reviewers accessing the standalone web UI at `https://dalibenj.com/portfolio/ask-itudalibenj.com/portfolio/ask-itu`).  
  * External MCP Clients (AI copilots and IDE agents connecting via Streamable HTTP at `https://dalibenj.com/portfolio/ask-itudalibenj.com/portfolio/ask-itu/mcp` or locally via `stdio`).  
* **Core Application Stack (Containerized on VPS):**  
  * Reverse Proxy (TLS 1.3 termination, rate limiting, security headers, SSE/streaming pass-through).  
  * Web UI & Agent Orchestrator Service (serves standalone SPA/HTML interface, executes multi-tool queries against the internal MCP server via an LLM backend, streams live tool-call traces, and serves graph visualization payloads).  
  * One-ITU MCP Server (FastMCP runtime exposing deterministic tools across three domain suites plus shared provenance middleware).  
  * Local Storage Layer (read-only `corpus.db` SQLite \+ FTS5 \+ in-memory NetworkX citation graph; separate writable `runtime.db` for API TTL cache and anonymized request/audit telemetry).  
* **Outbound Upstream Dependencies:**  
  * ITU DataHub Public REST API (`api.datahub.itu.int/v2`).  
  * IETF Datatracker Public REST API (`datatracker.ietf.org/api/v1`).  
  * Configured LLM Inference API (used strictly by the hosted Web Playground orchestrator and optional plain-language synthesis, never required for deterministic MCP corpus lookups).

## **3.2 Product Functions**

The System provides four primary functional pillars:

| Pillar | Capability Summary |
| :---- | :---- |
| **Live Data MCP Bridge (ITU-D / Cross-Sector)** | Discovers ICT indicators, normalizes country names to ISO 3166-1 alpha-3 codes, fetches live time-series data and methodology definitions from ITU DataHub v2, queries ITU-related liaison statements from IETF Datatracker, caches responses, and sanitizes upstream HTTP/runtime failures. |
| **Radio Regulations Clause Translator (ITU-R)** | Performs deterministic lookups by Article, frequency band, ITU Region, or exact Footnote identifier (e.g., `5.430A`), returns verbatim treaty text, and generates citation-locked plain-language explanations with zero unanchored claims. |
| **Cross-Standard Conflict Mapper (ITU-T / ITU-R)** | Traverses a directed normative citation graph built from ingested Recommendations, flags links pointing to `Superseded` or `Withdrawn` editions, compares diverging definitions of shared technical terms across documents, and exports graph JSON for interactive visualization. |
| **Hosted WebWeb Playground & Audit Surface** | Delivers a dedicated, zero-setup web application on `dalibenj.com/portfolio/ask-ituhttps://dalibenj.com/portfolio/ask-itu` with preloaded multi-sector compound prompts, real-time MCP tool trace and provenance inspection, interactive conflict graph rendering, and one-click MCP client connection snippets. |

## **3.3 User Characteristics**

| User Class | Technical Expertise | Primary Goal | Interaction Mode |
| :---- | :---- | :---- | :---- |
| **Hiring Panel & Executive Reviewers** | Low to high (CIO, ISD managers, HR, senior architects) | Evaluate architectural rigor, governance posture, and ITU domain alignment in under 3 minutes | Hosted Web UI on `dalibenj.com/portfolio/ask-ituhttps://dalibenj.com/portfolio/ask-itu` using preloaded hero prompts |
| **AI / Platform Engineers** | High (familiar with MCP, REST APIs, Python, Docker) | Inspect tool schemas, connect their own MCP client, verify latency/error handling, and audit code quality | Streamable HTTP `/portfolio/ask-itu/portfolio/ask-itu/mcp` endpoint, JSON-RPC tool discovery, and Git repository |
| **Telecom & Policy Analysts** | Domain-expert in spectrum/standards; moderate software literacy | Verify live ICT metrics, read Radio Regulations footnotes quickly, and spot stale standard references | Hosted Web UI custom queries and citation verification links |
| **System Administrator (Owner)** | High (Linux, Docker, Caddy, DNS, Python) | Deploy, monitor, update corpus slices, manage API cost ceilings, and isolate VPS workloads | SSH/CLI, Docker Compose, ingestion CLI, health/metrics endpoints |

## **3.4 Limitations**

* **LIM-01 (Bounded Initial Corpus):** Version 1.0 offline corpora are limited to the selected IMT / 5G mid-band vertical slice (Article 5 3300–3800 MHz allocations/footnotes and 15–20 public ITU-R/ITU-T Recommendations) to guarantee high extraction accuracy within the initial delivery timeline.  
* **LIM-02 (Public Data Only):** The System relies exclusively on publicly accessible ITU and IETF sources; member-only ITU-T Study Group contributions and internal databases are unavailable.  
* **LIM-03 (Upstream API Stability):** ITU DataHub v2 is an unauthenticated public backend whose schema or availability may change without notice; live responses depend on upstream reachability when cache entries expire.  
* **LIM-04 (Single-Node VPS Resources):** The System runs on a single VPS shared with other personal services; heavy concurrent LLM orchestration or unbounded PDF parsing at runtime is prohibited.  
* **LIM-05 (Non-Authoritative Legal Output):** Plain-language translations of Radio Regulations clauses are assistive interpretations; only the verbatim treaty text and official ITU publications hold legal force.

# **4\. References**

1. **ISO/IEC/IEEE 29148:2018**, *Systems and software engineering — Life cycle processes — Requirements engineering*, Clause 9.6 (Software Requirements Specification).  
2. **Model Context Protocol (MCP) Specification**, Streamable HTTP and stdio Transport Specifications, JSON-RPC 2.0 message framing (`modelcontextprotocol.io`).  
3. **ITU Radio Regulations, Edition of 2024**, Volume 1 (Articles, specifically Article 5 — Frequency Allocations) and Volume 2 (Appendices), International Telecommunication Union.  
4. **ITU DataHub Public API v2**, `https://api.datahub.itu.int/v2` (ICT indicators, IDI, and metadata endpoints).  
5. **IETF Datatracker Public REST API v1**, `https://datatracker.ietf.org/api/v1/` (Liaison statements and standards document metadata).  
6. **Public ITU-R M-Series and ITU-T Y.3100-Series Recommendations**, freely downloadable via `itu.int/pub/R-REC` and `itu.int/pub/T-REC`.  
7. **ISO 3166-1:2020**, *Codes for the representation of names of countries and their subdivisions — Part 1: Country code* (Alpha-3 codes).  
8. **W3C Web Content Accessibility Guidelines (WCAG) 2.1**, Level AA.  
9. **OWASP API Security Top 10 (2023)** and **OWASP Top 10 for LLM Applications**.  
10. **United Nations System White Paper on AI Governance / Principles for the Ethical Use of AI in the United Nations System** (transparency, accountability, human oversight, privacy).

# **5\. Specific Requirements**

Requirement identifiers follow the convention `REQ-<CATEGORY>-<NUMBER>`. Mandatory requirements use **shall**; recommendations use **should**; optional permissions use **may**.

## **5.1 External Interfaces**

### **5.1.1 User Interfaces**

* **REQ-UI-001 (Sub-Path Standalone Page & Self-Contained Boundary):** The System shall render as an independent, standalone web application served at `https://dalibenj.com/portfolio/ask-itu` (with trailing-slash normalization), visually and functionally isolated from the main dalibenj.com website. The interface shall not include any navigation links, logo redirects, breadcrumbs, or footer links pointing back to dalibenj.comStandalone Subpath Application — No Root-Site Link-Back): The System shall render as an independent, self-contained web application served at https\://dalibenj.com/portfolio/ask-itu, visually and navigationally isolated from the rest of dalibenj.com. The System shall not display navigation bars, breadcrumbs, home icons, header links, or footer links pointing back to https\://dalibenj.com or any other page on .  
* **REQ-UI-002 (Three-Pane Analytical Workspace):** On desktop viewports (width greater than or equal to 1024 px), the web UI shall present three synchronized functional views:  
  1. **Query & Citation-Locked Answer Pane:** Displays user prompts, streaming synthesized answers, clickable inline citation anchors, and explicit legal/scope disclaimers.  
  2. **Live MCP Tool Trace & Provenance Inspector:** Displays each invoked MCP tool name, validated input arguments, execution latency in milliseconds, cache hit/miss status, and expandable raw Governance & Provenance Envelope JSON.  
  3. **Interactive Normative Conflict Graph Pane:** Renders a pan-and-zoom directed dependency graph for referenced standards, visually distinguishing `In Force`, `Superseded`, and `Withdrawn` nodes and highlighting stale normative edges.  
* **REQ-UI-003 (Responsive Mobile Layout):** On viewports narrower than 1024 px, the web UI shall collapse the three panes into accessible tabbed views without horizontal overflow or loss of functionality.  
* **REQ-UI-004 (Preloaded Compound Hero Prompts):** The web UI shall display at least three one-click preloaded example prompts on initial load, including at least one cross-sectoral "Hero Query" that triggers tools from all three suites (Live Data, Radio Regulations, and Conflict Mapper) in a single turn.  
* **REQ-UI-005 (MCP Client Connection Panel):** The web UI shall expose an accessible "Connect Your MCP Client" modal or drawer displaying the live Streamable HTTP endpoint URL (`https://dalibenj.com/portfolio/ask-itudalibenj.com/portfolio/ask-itu/mcp`), available tool catalog, and copy-ready configuration snippets for standard MCP clients.  
* **REQ-UI-006 (Error & Degradation Feedback):** When an upstream API or LLM provider is unavailable or rate-limited, the web UI shall display a human-readable status banner indicating which data source degraded without crashing the interface or exposing stack traces.

### **5.1.2 Hardware Interfaces**

* **REQ-HW-001 (VPS Resource Envelope):** The complete containerized System (MCP server, web backend/frontend, SQLite databases, and in-memory graph) shall operate within a maximum steady-state memory footprint of 1024 MB RAM and 2 vCPUs on the host Debian Linux VPS.  
* **REQ-HW-002 (Storage Footprint):** The persistent storage footprint for the v1 vertical slice (SQLite corpus database, runtime cache/audit database, and container images) shall not exceed 2 GB of disk space.

### **5.1.3 Software Interfaces**

* **REQ-SW-001 (ITU DataHub v2 Interface):** The System shall communicate with `https://api.datahub.itu.int/v2` via asynchronous HTTPS requests (`httpx`) with explicit connect/read timeouts, user-agent identification, and defensive schema parsing capable of handling plain-text error responses and malformed nested payloads.  
* **REQ-SW-002 (IETF Datatracker v1 Interface):** The System shall query `https://datatracker.ietf.org/api/v1/liaison/liaisonstatement/` and related document endpoints using JSON `Accept` headers and pagination limits.  
* **REQ-SW-003 (MCP Transport Interfaces):** The MCP server shall implement the Model Context Protocol over both:  
  1. `stdio` transport (for local CLI execution and automated testing).  
  2. Streamable HTTP transport exposed at `/portfolio/ask-itu/mcp` (routed internally to `/mcp` on the MCP server container, portfolio/ask-itu/mcp (externally routed via reverse proxy with configurable ROOT\_PATH, for remote client connections and internal playground orchestration).  
* **REQ-SW-004 (LLM Provider Abstraction):** The Web Playground orchestrator shall interface with external LLM providers through a provider-agnostic adapter (OpenAI-compatible or configurable provider via environment variables) supporting structured tool calling, so the underlying model can be swapped without modifying MCP tools or frontend code.  
* **REQ-SW-005 (Offline PDF Ingestion Interface):** The System shall provide a standalone Python CLI (`ingest.py`) utilizing PyMuPDF (`fitz`) to extract structured Radio Regulations clauses/footnotes and Recommendation normative references from local PDF files into `corpus.db`.  
* **REQ-SW-006 (Embedded Database & Graph Interfaces):** The MCP server shall interface with SQLite 3 (including the FTS5 extension) for structured/full-text storage and load the normative citation graph into an in-memory `NetworkX` directed graph at startup.

### **5.1.4 Communications Interfaces**

* **REQ-CM-001 (Path-Prefix Routing & Base-Path Awareness):** The System shall be served strictly under the path prefix `/portfolio/ask-itu` on the existing `dalibenj.com` domain via VPS reverse proxy path matching. All frontend static asset URLs, API fetches, SSE streams, and MCP endpoint references shall respect the `/portfolio/ask-itu` base path without leaking requests to the root domainSubpath Routing & Base-Path Asset Resolution): The VPS reverse proxy shall route all requests matching /portfolio/ask-itu and /portfolio/ask-itu/\* on dalibenj.com to the System's containerized services without altering any other route on dalibenj.com; all frontend static assets, API calls, and streaming endpoints shall resolve cleanly under the /portfolio/ask-itu base path with zero broken root-relative asset requests.  
* **REQ-CM-002 (Mandatory TLS Encryption):** All public HTTP traffic on port 80 for `https://dalibenj.com/portfolio/ask-itu/*` shall issue a permanent 301 redirect to HTTPS on port 443 using TLS 1.2 or TLS 1.3 via the host reverse proxy's managed certificate for dalibenj.comhttps://dalibenj.com/portfolio/ask-itu shall issue a permanent 301 redirect to HTTPS on port 443 using TLS 1.2 or TLS 1.3 under the existing automated TLS certificate for dalibenj.com.  
* **REQ-CM-003 (Streaming Reverse Proxy Support):** The reverse proxy configuration `/portfolio/ask-itu/mcp` and `/portfolio/ask-itu/api/chat/stream` shall disable response bufferingshall disable response buffering for /portfolio/ask-itu/mcp and /portfolio/ask-itu so Server-Sent Events (SSE) and Streamable HTTP chunks flush in real time.  
* **REQ-CM-004 (Internal Container Networking):** Communication between the reverse proxy, Web Playground backend, and MCP server shall traverse an isolated internal Docker bridge network or loopback interface; internal service ports shall not be directly exposed on public VPS network interfaces.  
* **REQ-CM-005 (CORS Policy):** The System shall restrict Cross-Origin Resource Sharing (CORS) on `/portfolio/ask-itu/api/*` endpoints to the exact origin `https://dalibenj.com`, while configuring `/portfolio/ask-ituportfolio/ask-itu/api/* endpoints to the exact origin (https://dalibenj.com), while configuring /portfolio/ask-itu/mcp` headers per the MCP Streamable HTTP specification.

## **5.2 Functions**

### **5.2.1 Unified Governance & Provenance Envelope**

* **REQ-FN-001 (Standardized Provenance Envelope):** Every MCP tool response across all three suites shall return a structured JSON object containing a mandatory `provenance` block alongside its `data` payload, comprising:  
  * `source_system` (e.g., `ITU_DATAHUB_V2`, `IETF_DATATRACKER_V1`, `ITU_RR_2024`, `ITU_STANDARDS_GRAPH`)  
  * `document_or_endpoint` (exact API path or Recommendation/Article identifier)  
  * `edition_or_fetched_utc` (document edition date or ISO 8601 UTC retrieval timestamp)  
  * `exact_anchors` (array of verifiable URLs, indicator codes, footnote numbers, or page/section anchors)  
  * `cache_status` (`LIVE`, `CACHE_HIT`, `LOCAL_CORPUS`, or `STALE_FALLBACK`)  
  * `verification_status` (`VERIFIED_EXACT`, `PARTIAL_MATCH`, or `NOT_FOUND`)  
* **REQ-FN-002 (Strict Input Validation):** Every MCP tool shall validate incoming parameters against strict Pydantic v2 schemas before executing upstream calls or SQL queries, returning structured, actionable validation errors on invalid inputs.  
* **REQ-FN-003 (Context-Window Guardrails):** Every MCP tool shall enforce a configurable maximum payload size (default: 16 KB serialized JSON), automatically truncating excess records and attaching a `truncated: true` flag and `total_available` count to prevent agent context bloat.  
* **REQ-FN-004 (Audit Telemetry Logging):** Every MCP tool invocation shall append a sanitized audit record to `runtime.db` capturing timestamp (UTC), tool name, hashed client session identifier, latency (ms), status code, and cache status, while excluding raw IP addresses and personal identifiers.

### **5.2.2 Suite A — Live Data MCP Bridge**

* **REQ-FN-101 (`search_ict_indicators`):** The System shall provide a tool accepting a natural-language keyword query and optional sector/topic filter that searches ITU DataHub indicator catalogs and returns ranked matching indicator codes, names, units, and brief descriptions.  
* **REQ-FN-102 (`get_country_indicator_series`):** The System shall provide a tool accepting a country name or ISO code, an indicator code, and optional start/end years that normalizes the country to ISO 3166-1 alpha-3, queries ITU DataHub v2, and returns chronologically sorted `(year, value, unit, note)` tuples.  
* **REQ-FN-103 (`compare_countries_connectivity`):** The System shall provide a tool accepting 2 to 6 countries and 1 to 5 indicator codes that aligns data on the latest common or most recent available year per country, explicitly flagging year mismatches and missing observations rather than interpolating silently.  
* **REQ-FN-104 (`get_indicator_methodology`):** The System shall provide a tool accepting an indicator code that returns its official definition, unit of measurement, collection scope, and known methodology caveats from ITU DataHub metadata.  
* **REQ-FN-105 (`search_itu_liaison_statements`):** The System shall provide a tool accepting keyword, ITU Study Group identifier (e.g., `SG13`, `SG17`, `ITU-R`), date range, and action-required filter that queries IETF Datatracker v1 and returns structured liaison metadata (title, sender/receiver bodies, posted date, deadline, action type, and direct official URL).  
* **REQ-FN-106 (Caching & Upstream Error Sanitization):** The System shall cache successful upstream API responses in `runtime.db` with configurable TTL (default: 6 hours for ITU DataHub series, 24 hours for indicator catalogs/methodology, 1 hour for IETF liaisons). If an upstream endpoint returns HTTP 5xx, timeout, or an unparseable error string, the System shall serve the last valid cached response tagged `STALE_FALLBACK` if available, or return a clean structured error without raw upstream stack traces.

### **5.2.3 Suite B — Radio Regulations Clause Translator**

* **REQ-FN-201 (`lookup_rr_article_allocation`):** The System shall provide a tool accepting a frequency value or range (in MHz or GHz) and an optional ITU Region (`Region 1`, `Region 2`, `Region 3`, or `All`) that queries `corpus.db` and returns all intersecting Article 5 frequency allocation bands, primary/secondary radiocommunication services (preserving uppercase/lowercase treaty convention), and attached footnote IDs.  
* **REQ-FN-202 (`resolve_rr_footnote`):** The System shall provide a tool accepting one or more exact footnote identifiers (e.g., `5.430A`, `5.431B`) that retrieves the verbatim 2024 Edition text, page anchor, referenced countries/administrations, and cross-referenced footnotes or ITU-R Resolutions.  
* **REQ-FN-203 (`search_rr_clauses`):** The System shall provide an FTS5 full-text search tool over ingested Radio Regulations clauses and footnotes supporting phrase and country-name filtering (e.g., "Kenya", "IMT", "fixed-satellite").  
* **REQ-FN-204 (`explain_clause_with_anchors`):** The System shall provide a structured translation helper (or citation-locked prompt template resource) that maps dense regulatory obligations—such as power flux-density limits, coordination triggers under Article 9, and service priority rules—into structured plain-language fields (`binding_scope`, `affected_services`, `geographic_applicability`, `technical_conditions`, `cited_anchors`) strictly derived from verbatim retrieved text.  
* **REQ-FN-205 (Zero-Hallucination Boundary Enforcement):** If a requested frequency band or footnote ID falls outside the ingested v1 vertical slice, the tool shall return `verification_status: "NOT_FOUND"` with an explicit statement of the ingested corpus boundary (e.g., "v1 corpus covers Article 5 3300–3800 MHz") and shall never fabricate treaty text.

### **5.2.4 Suite C — Cross-Standard Conflict Mapper**

* **REQ-FN-301 (`trace_normative_refs`):** The System shall provide a tool accepting a Recommendation identifier (e.g., `ITU-T Y.3100`, `ITU-R M.2083`) and traversal depth (1 to 3 hops) that returns all outbound normative references and inbound citing documents along with each node's edition date and publication status (`In Force`, `Superseded`, `Withdrawn`, `Unknown`).  
* **REQ-FN-302 (`detect_standard_conflicts`):** The System shall provide a tool accepting a single Recommendation ID or a set of Recommendation IDs that traverses the citation graph and returns an itemized conflict report categorizing:  
  * `SUPERSEDED_REFERENCE`: An active (`In Force`) document normatively cites a `Superseded` or `Withdrawn` Recommendation or edition.  
  * `VERSION_DRIFT`: Two related documents in the queried subgraph cite different editions of the same target Recommendation.  
  * `UNRESOLVED_REFERENCE`: A normative reference points to a document not yet indexed in `corpus.db`.  
* **REQ-FN-303 (`compare_term_definitions`):** The System shall provide a tool accepting a technical term (e.g., `IMT-2020`, `network slicing`, `fixed-satellite service`) that retrieves verbatim definitions across all ingested Recommendations, highlighting exact source clauses and flagging semantic or scope divergences.  
* **REQ-FN-304 (`get_conflict_subgraph`):** The System shall provide a tool or API endpoint returning a normalized JSON graph (`nodes` with status/sector metadata and `edges` with reference type and conflict severity) consumable directly by the frontend Interactive Conflict Graph Pane.  
* **REQ-FN-305 (Reproducible Corpus Ingestion Pipeline):** The offline CLI (`ingest.py`) shall parse Radio Regulations Article 5 tables/footnotes and ITU-R/ITU-T Recommendation PDFs using deterministic regular expressions (matching normative patterns such as `ITU-[RT]\s+[A-Z]\.\d+`), persist extracted records idempotently into `corpus.db`, and output a build verification report summarizing extracted node, edge, footnote, and conflict counts.

### **5.2.5 Interactive Playground & Agent Orchestration**

* **REQ-FN-401 (Internal MCP Client Orchestration):** The Web Playground backend shall connect to the One-ITU MCP Server via the standard MCP client protocol (no bypassed internal Python shortcuts) so that every demonstration genuinely exercises the MCP tool discovery and invocation lifecycle.  
* **REQ-FN-402 (Real-Time Execution Telemetry):** As the orchestrator executes multi-step tool calls, the backend shall stream structured progress events (`tool_start`, `tool_result`, `graph_update`, `answer_token`, `done`) to the Web UI via Server-Sent Events (SSE).  
* **REQ-FN-403 (Citation Enforcement in Synthesis):** The playground system prompt and post-processing validator shall require every numerical metric, regulatory claim, and conflict finding in the synthesized answer to carry an inline anchor matching a tool output from the current turn.  
* **REQ-FN-404 (Deterministic Cached Replay Mode):** The Web Playground shall store verified snapshot transcripts for the preloaded Hero Queries so that if the external LLM API quota is exhausted or temporarily unreachable, reviewers can still inspect a clearly labeled "Cached Replay" of the full MCP trace and conflict graph.

## **5.3 Usability Requirements**

* **REQ-US-001 (Time-to-First-Insight):** A first-time visitor arriving at `https://dalibenj.com/portfolio/ask-itudalibenj.com/portfolio/ask-itu` shall be able to trigger a preloaded multi-sector Hero Query and observe live MCP tool execution in one click with zero login, API key entry, or local installation.  
* **REQ-US-002 (Transparent Scope, Non-Affiliation & Legal Notice):** The UI header and footer shall clearly state that the System is an independent, unofficial technical proof-of-concept powered by public ITU and IETF data, is not affiliated with, endorsed by, or operated by the International Telecommunication Union, specifies the exact v1 corpus boundary, and provides non-authoritative outputs.  
* **REQ-US-003 (Developer Self-Service):** The UI shall provide copy-to-clipboard buttons for the remote `/portfolio/ask-itu/portfolio/ask-itu/mcp` endpoint URL, sample MCP client JSON configuration, and individual tool provenance JSON payloads.  
* **REQ-US-004 (Accessibility Compliance):** The web UI shall conform to WCAG 2.1 Level AA for color contrast (minimum 4.5:1 for normal text), keyboard navigation across tabs and buttons, semantic HTML landmarks, and non-color-only status indicators (icons/labels in addition to red/amber/green badges on the conflict graph).

## **5.4 Performance Requirements**

* **REQ-PF-001 (Local Corpus & Graph Tool Latency):** All MCP tools querying `corpus.db` or the in-memory NetworkX graph (Suites B and C) shall complete in less than or equal to 150 ms at the 95th percentile (p95) under normal VPS load.  
* **REQ-PF-002 (Cached Live API Latency):** Cached responses from Suite A tools (`CACHE_HIT`) shall complete in less than or equal to 200 ms at p95.  
* **REQ-PF-003 (Upstream Timeout & Bounded Failure):** Uncached outbound HTTP calls to ITU DataHub v2 or IETF Datatracker shall enforce a maximum timeout of 10 seconds per request with at most 1 retry on transient 5xx errors before triggering stale-cache fallback or structured error return.  
* **REQ-PF-004 (First-Byte UI & Streaming Latency):** The static web application shell shall load in less than or equal to 1.5 seconds on a standard broadband connection, and SSE stream initialization after prompt submission shall begin within 500 ms.  
* **REQ-PF-005 (Concurrency Target):** The deployed VPS stack shall sustain at least 10 concurrent active playground/MCP sessions without exceeding the 1024 MB memory limit or dropping requests.

## **5.5 Logical Database Requirements**

The System shall maintain two physically separate SQLite 3 databases to isolate immutable ingested knowledge from mutable runtime state: `corpus.db` (mounted read-only at runtime) and runtime.db (writable with WAL mode enabled).

### **5.5.1 Core Logical Entities (`corpus.db` — Read-Only at Runtime)**

| Table / Entity | Key Columns | Purpose & Integrity Constraints |
| :---- | :---- | :---- |
| `rr_allocations` | `id` (PK), `freq_start_mhz`, `freq_end_mhz`, `region` (`1`, `2`, `3`), `services_json`, `footnote_ids_json`, `edition`, `source_page` | Stores Article 5 frequency allocation rows; indexed on `(freq_start_mhz, freq_end_mhz, region)`. |
| `rr_footnotes` | `footnote_id` (PK, e.g. `5.430A`), `verbatim_text`, `countries_json`, `cross_refs_json`, `edition`, `source_page` | Stores exact Radio Regulations footnote texts with normalized country and cross-reference metadata. |
| `rr_clauses_fts` | FTS5 virtual table over `footnote_id`, `verbatim_text`, `countries_json` | Enables fast ranked full-text search across Radio Regulations text. |
| `standards_nodes` | `doc_id` (PK, e.g. `ITU-T Y.3100`), `sector` (`ITU-R`, `ITU-T`, `ITU-D`), `title`, `edition_date`, `status` (`In Force`, `Superseded`, `Withdrawn`, `External`), `superseded_by` (nullable FK), `source_url` | Canonical registry of ingested and referenced technical Recommendations. |
| `citation_edges` | `id` (PK), `source_doc_id` (FK), `target_doc_id` (FK), `cited_edition`, `ref_type` (`Normative`, `Informative`), `source_section`, `excerpt` | Directed citation graph edges powering conflict and stale-reference detection. |
| `term_definitions` | `id` (PK), `term_normalized`, `term_display`, `doc_id` (FK), `clause_ref`, `definition_text` | Enables cross-standard comparison of technical definitions across Recommendations. |

### **5.5.2 Runtime Entities (`runtime.db` — Writable, WAL Mode)**

| Table / Entity | Key Columns | Purpose & Retention |
| :---- | :---- | :---- |
| `api_cache` | `cache_key` (PK), `source_system`, `payload_json`, `fetched_at_utc`, `expires_at_utc` | Persistent TTL cache for ITU DataHub and IETF Datatracker responses. |
| `audit_log` | `id` (PK), `timestamp_utc`, `session_hash`, `tool_name`, `latency_ms`, `cache_status`, `verification_status`, `error_code` | Operational observability and governance audit trail; rows older than 90 days shall be pruned automatically. |
| `demo_replays` | `prompt_id` (PK), `prompt_text`, `events_json`, `captured_at_utc` | Stores verified deterministic replay traces for preloaded Hero Queries. |

* **REQ-DB-001 (Database Separation):** The System shall mount `corpus.db` in read-only mode inside the running MCP server container to guarantee that no runtime request can mutate treaty or standards records.  
* **REQ-DB-002 (WAL Concurrency):** `runtime.db` shall operate in SQLite Write-Ahead Logging (`PRAGMA journal_mode=WAL`) mode with a busy timeout of at least 5000 ms to prevent lock contention under concurrent reads/writes.  
* **REQ-DB-003 (Referential Integrity):** Foreign key constraints (`PRAGMA foreign_keys=ON`) shall be enforced during ingestion and validation so no `citation_edges` or `term_definitions` record references a non-existent `standards_nodes` entry.

## **5.6 Design Constraints**

* **REQ-DC-001 (VPS Sub-Path Isolation):** The System shall be deployed as an isolated Docker Compose stack on the owner's Debian Linux VPS, routed exclusively under the sub-path `https://dalibenj.com/portfolio/ask-itu` via the VPS reverse proxy, without altering existing web applications, containers, or other routes on dalibenj.comSubpath Isolation): The System shall be deployed as an isolated Docker Compose stack on the owner's Debian Linux VPS, routed exclusively to its dedicated subpath (https\://dalibenj.com/portfolio/ask-itu.  
* **REQ-DC-002 (Zero External Infrastructure Dependencies):** Beyond the single VPS host and public outbound HTTPS APIs, the System shall not require external managed databases (e.g., Neo4j, Pinecone, PostgreSQL cloud instances) or paid SaaS hosting tiers.  
* **REQ-DC-003 (Strict Read-Only MCP Semantics):** All registered MCP tools shall be annotated with `readOnlyHint: true`, `destructiveHint: false`, and `idempotentHint: true`, and shall never write to user filesystems or external APIs.  
* **REQ-DC-004 (Technology Stack Baseline):** The backend and MCP server shall be implemented in Python 3.11+ using `FastMCP` / official MCP Python SDK, `FastAPI`, `Pydantic v2`, `httpx`, `PyMuPDF`, `SQLite3`, and `NetworkX`.  
* **REQ-DC-005 (Single-Command Reproducibility):** Both local execution and VPS deployment shall be reproducible via a single `docker compose up -d` command plus a documented `.env.example` template.  
* **REQ-DC-006 (ITU-Inspired Institutional Color Palette):** The visual theme shall harmonize with the recognizable institutional color palette of ITU web properties—using ITU/UN cyan-blue primary accents (\#009EDB / \#009CD5) and UN blue (\#4B92DB) for primary actions and active states, deep institutional navy/slate (\#0F2942 / \#1E293B) for high-contrast headings and body text, clean white (\#FFFFFF) and cool light-gray (\#F4F7FA) surfaces, and distinct semantic tones for the conflict graph (emerald for In Force, amber for Version Drift, crimson for Superseded/Withdrawn)—while maintaining WCAG 2.1 AA contrast ratios across all states.  
* **REQ-DC-007 (Institutional Typography & Layout Aesthetic):** The UI shall reflect the disciplined, document-centric design language of modern UN/ITU technical portals—combining crisp humanist or geometric sans-serif typography (e.g., Inter, Source Sans 3, or system sans-serif) for narrative content with a monospace typeface for Recommendation codes, Radio Regulations footnote IDs, ISO codes, and provenance JSON—arranged in clean bordered panels with restrained motion rather than flashy consumer styling.  
* **REQ-DC-008 (Strict Prohibition of Protected ITU Emblems & Impersonation):** Because the ITU name, logo, and emblem are legally protected and unauthorized use is prohibited, the System shall never reproduce or modify the official ITU logo, UN emblem, official ITU copyright statements, or verbatim itu.int navigation chrome. Any header icon or brand mark shall be wholly original (e.g., an abstract geometric signal/node icon paired with the text "One-ITU Intelligence Gateway").  
* **REQ-DC-009 (Persistent Unofficial-Prototype Visual Differentiation):** The top application bar shall feature a persistent, clearly legible badge distinguishing the site from official ITU portals (e.g., "INDEPENDENT TECHNICAL POC • UNOFFICIAL" or "UNOFFICIAL DEMO — PUBLIC ITU DATA"), and the HTML page title, favicon, and metadata shall explicitly avoid implying official ITU ownership or affiliation.  
* **REQ-DC-010 (Zero-Return Navigation Boundary):** The application chrome (header, sidebars, and footer) shall contain only in-app utility controls (e.g., preloaded Hero Queries, MCP Client Connection panel, corpus scope info) and external reference links to official public ITU/IETF source documents; it shall strictly omit any link, breadcrumb, or click-through back to dalibenj.com.  
* REQ-DC-006 (ITU-Harmonized Institutional Color Palette): The web UI shall adopt a restrained institutional color palette harmonized with ITU's public web properties—using ITU-inspired cerulean blue (\#009EDB) as the primary accent, deep institutional navy (\#004A7F / \#19486A) for primary headers, buttons, and high-contrast links, crisp white (\#FFFFFF) and cool neutral slate (\#F4F7FA, \#E2E8F0) for page and card surfaces, and dark slate (\#1E293B) for body copy—while ensuring all foreground/background text combinations satisfy WCAG 2.1 Level AA contrast (e.g., reserving \#009EDB for decorative accents, active borders, badges with dark/white high-contrast text, and data visualization series rather than small light-blue body text on white).  
* REQ-DC-007 (Institutional Typography & Structured Editorial Layout): The web UI shall use a clean, legible sans-serif typeface (e.g., Inter, Noto Sans, or system sans-serif stack) for headings, body prose, and structured tables paired with a monospace typeface (e.g., JetBrains Mono or Fira Code) for indicator codes, Radio Regulations footnote IDs, MCP JSON payloads, and endpoint URLs—reflecting the crisp, structured, data-first design language of multilateral telecom portals while avoiding playful consumer-app aesthetics.  
* REQ-DC-008 (Strict Non-Impersonation & Emblem Prohibition): The System shall not present itself as, imply official endorsement by, or impersonate an official ITU website. The System shall strictly prohibit use of the official ITU logo or emblem, the United Nations emblem, official ITU wordmark lockups, verbatim itu.int header or footer chrome, official ITU copyright notices, or itu.int-style navigation menus.  
* REQ-DC-009 (Distinct Unofficial Identity & Persistent Prototype Framing): The System shall display an original, non-official geometric project mark paired with the title "One-ITU Intelligence Gateway" and a persistent, clearly visible status badge in the top bar (e.g., Independent Technical PoC or Unofficial Prototype), complemented by a concise, unmistakable disclaimer noting that the application is an independent engineering demonstration consuming public ITU and IETF data and is not affiliated with or endorsed by the ITU.  
* REQ-DC-010 (Zero Personal-Portfolio Chrome): Consistent with REQ-UI-001, the application shell at /portfolio/ask-itu shall omit personal-blog/portfolio navigation bars, shared root-site stylesheets, or outbound links to dalibenj.com, presenting a focused standalone technical workspace.

## **5.7 Standards Compliance**

* **REQ-SC-001 (MCP Protocol Compliance):** Tool schemas, JSON-RPC 2.0 envelopes, error codes, and Streamable HTTP session handling shall conform to the current Model Context Protocol specification so unmodified third-party MCP clients can discover and invoke every tool.  
* **REQ-SC-002 (Geographic Coding Standard):** All country identifiers accepted or emitted by Suite A tools shall normalize to ISO 3166-1 alpha-3 codes (while accepting common country names and alpha-2 codes as user-friendly inputs).  
* **REQ-SC-003 (HTTP & Security Headers):** All HTTPS responses from `https://dalibenj.com/portfolio/ask-ituhttps://dalibenj.com/portfolio/ask-itu` shall include standard security headers: `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, and a restrictive `Content-Security-Policy`.  
* **REQ-SC-004 (Responsible AI & Governance Alignment):** Tool outputs and UI synthesis shall embody UN Responsible AI principles—specifically transparency (exposed tool traces), auditability (provenance envelopes and audit logs), and bounded accuracy (explicit refusal when outside ingested corpus scope).

## **5.8 Software System Attributes**

### **5.8.1 Reliability**

* **REQ-QA-001 (Graceful Upstream Failure):** Failure of any single upstream API (ITU DataHub or IETF Datatracker) shall not prevent Suites B and C (local Radio Regulations and Conflict Mapper) from operating normally.  
* **REQ-QA-002 (Container Auto-Recovery):** Docker containers shall configure `restart: unless-stopped` and native `HEALTHCHECK` probes against `/health`, verifying both HTTP liveness and read-only access to `corpus.db`.

### **5.8.2 Availability**

* **REQ-QA-003 (Target Uptime):** The hosted service at `https://dalibenj.com/portfolio/ask-itu` shall maintain at least 99.0% availability throughout the active recruitment and portfolio evaluation period.

### **5.8.3 Security**

* **REQ-QA-004 (Abuse & Cost Protection):** The System shall enforce per-IP rate limiting at the reverse proxy and/or application layer (default: 30 requests/minute on `/portfolio/ask-itu/mcp`, 10 LLM-orchestrated turns/minute and a configurable daily global LLM token/spend cap on `/portfolio/ask-itu/api/chat`) to prevent abuse and runaway API bills on the public endpointportfolio/ask-itu/mcp, 10 LLM-orchestrated turns/minute and a configurable daily global LLM token/spend cap on /portfolio/ask-itu/api/chat) to prevent abuse and runaway API bills on the public endpoint.  
* **REQ-QA-005 (Secret Management):** All LLM API keys and configuration secrets shall be injected strictly via environment variables (`.env` excluded from version control); zero credentials shall appear in source code, Docker images, client-side JavaScript, or logs.  
* **REQ-QA-006 (Prompt Injection & SSRF Hardening):** Tool inputs shall never permit arbitrary user-supplied URLs (strict domain allowlist: `api.datahub.itu.int` and `datatracker.ietf.org` only), SQL queries shall use parameterized bindings exclusively, and the orchestrator shall treat retrieved external text as untrusted data separated from system instructions.  
* **REQ-QA-007 (Least-Privilege Runtime):** All application containers shall execute as a non-root Linux user with dropped unnecessary capabilities and a read-only mount for `corpus.db`.

### **5.8.4 Maintainability**

* **REQ-QA-008 (Modular Tool Suite Architecture):** Suites A, B, and C shall reside in cleanly separated Python modules with automated unit and contract tests (`pytest`) covering Pydantic schemas, provenance envelopes, regex extractors, and mocked upstream API failure modes.

### **5.8.5 Portability**

* **REQ-QA-009 (Dual Deployment Portability):** The MCP server package shall run identically inside the VPS Docker container (Streamable HTTP) and on any developer workstation via `uvx` / `python -m` (`stdio` transport) with zero code modifications.

# **6\. Verification**

Every requirement in Section 5 shall be verified prior to publishing the subdomain URL on the portfolio using one or more of the following ISO/IEC/IEEE 29148:2018 verification methods:

* **Inspection (I):** Manual review of source code, Dockerfiles, reverse proxy configs, schema definitions, and documentation.  
* **Analysis (A):** Automated static checks, resource profiling, latency percentile evaluation, and graph completeness analysis.  
* **Demonstration (D):** Live end-to-end execution in a browser and an external MCP client (e.g., Claude Desktop / MCP Inspector).  
* **Test (T):** Automated unit, integration, contract, and security tests executed via `pytest` and HTTP test harnesses.

## **6.1 Requirements Verification & Traceability Matrix**

| Requirement IDs | Category | Verification Method | Acceptance Criteria | ITU Vacancy Alignment |
| :---- | :---- | :---- | :---- | :---- |
| `REQ-UI-001` – `REQ-UI-006` | User Interfaces | D, I | Standalone page loads at `https://dalibenj.com/portfolio/ask-itu` with zero links back to dalibenj.com; all 3 panes synchronize on Hero Query; mobile tabs work cleanly; MCP config panel copies valid JSON pointing to /portfolio/ask-itu/mcpdalibenj.com/portfolio/ask-itu; confirms zero outbound links back to . | "Ask ITU AI" PoC & Stakeholder Enablement |
| `REQ-HW-001` – `REQ-HW-002` | Hardware Envelope | A | `docker stats` confirms RAM \<= 1024 MB under 10 concurrent requests; disk usage \<= 2 GB. | Scalable Enterprise Patterns |
| `REQ-SW-001` – `REQ-SW-006` | Software Interfaces | T, D | Integration tests pass against live/recorded ITU DataHub v2 & IETF v1 responses; MCP Inspector discovers all tools on both `stdio` and `/mcp`. | APIs, Integrations & Copilots |
| `REQ-CM-001` – `REQ-CM-005` | Communications | T, I | Reverse proxy routes `/portfolio/ask-itu*` with zero broken base-path assets while leaving root `dalibenj.com` routes untouched; HTTPS returns valid TLS cert; HTTP redirects 301; SSE chunks stream incrementally without proxy buffering. | ISD Cybersecurity & Infrastructure |
| `REQ-FN-001` – `REQ-FN-004` | Provenance & Governance | T | 100% of tool responses validate against the Provenance Envelope schema; oversized payloads truncate at \<= 16 KB; sanitized audit rows written to `runtime.db`. | AI Governance & Guardrails |
| `REQ-FN-101` – `REQ-FN-106` | Suite A (Live Data) | T, D | Country names normalize to ISO-3; multi-country comparison flags year gaps; simulated upstream 500 error serves `STALE_FALLBACK` or clean structured error. | Live Knowledge Retrieval & Automation |
| `REQ-FN-201` – `REQ-FN-205` | Suite B (RR Translator) | T, D | Querying 3400–3600 MHz Region 1 returns exact Article 5 allocations and `5.430A`/`5.431B` verbatim text; out-of-slice frequency returns `NOT_FOUND` with zero fabrication. | Citation-Locked Enterprise Search |
| `REQ-FN-301` – `REQ-FN-305` | Suite C (Conflict Mapper) | T, A | Ingested 15–20 PDFs populate SQLite \+ NetworkX; `detect_standard_conflicts` accurately flags \>= 2 real `SUPERSEDED_REFERENCE` edges; `ingest.py` is idempotent. | Study Group & Standards Support |
| `REQ-FN-401` – `REQ-FN-404` | Playground Orchestrator | D, T | Hero Query invokes tools across all 3 suites via MCP protocol; disabling LLM key cleanly triggers labeled Cached Replay mode. | Rapid Operational Delivery |
| `REQ-US-001` – `REQ-US-004` | Usability | D, A | First-click Hero Query executes in \< 10 s; Lighthouse/axe accessibility audit reports zero critical WCAG 2.1 AA violations. | Adoption & Enablement |
| `REQ-PF-001` – `REQ-PF-005` | Performance | A, T | Load test confirms p95 \<= 150 ms (local tools), p95 \<= 200 ms (cached API), and 10 concurrent sessions with 0% 5xx errors. | Operational Excellence |
| `REQ-DB-001` – `REQ-DB-003` | Database | I, T | Attempting a write to `corpus.db` from MCP container raises read-only error; `runtime.db` reports WAL mode; FK checks pass with 0 violations. | Data Governance & Integrity |
| `REQ-DC-001` – `REQ-DC-010010` | Design Constraints | I, D | `docker compose up -d` starts cleanlydalibenj.com routes remain unaffected; all tools declare `readOnlyHint: true`; visual inspection confirms ITU-inspired color tokens (\#009EDB / \#4B92DB) and institutional layout alongside a persistent Unofficial/Independent PoC badge, zero protected ITU logos or emblems, and zero links back to dalibenj.com; existing dalibenj.com root routes remain unaffected; all tools declare readOnlyHint: true; UI palette aligns with ITU themes with WCAG 2.1 AA contrast verified; zero ITU/UN emblems or official itu.int chrome; persistent unofficial prototype badge/disclaimer present; zero links back to root site. | Reusable Enterprise Architecture |
| `REQ-SC-001` – `REQ-SC-004` | Standards Compliance | T, I | Security header scan verifies HSTS/CSP/nosniff; MCP Inspector reports 0 schema errors; ISO-3 normalization unit tests pass 100%. | Standards & Responsible AI |
| `REQ-QA-001` – `REQ-QA-009` | System Attributes | T, I | Rate limiter returns HTTP 429 above threshold; SSRF/SQLi payloads rejected; container runs non-root (`id -u != 0`); `pytest` suite passes 100%. | Cybersecurity, Privacy & Maintainability |

# **7\. Supporting Information**

## **7.1 Glossary and Acronyms**

| Term / Acronym | Definition |
| :---- | :---- |
| **FTS5** | SQLite Full-Text Search version 5 extension enabling fast ranked lexical queries. |
| **IMT / IMT-2020** | International Mobile Telecommunications / ITU's global framework standard for 5G mobile broadband systems. |
| **ISD** | Information Services Department within the ITU General Secretariat. |
| **ITU (ITU-R / ITU-T / ITU-D)** | International Telecommunication Union and its three sectors: Radiocommunication (R), Standardization (T), and Development (D). |
| **MCP** | Model Context Protocol — open JSON-RPC 2.0 standard connecting AI assistants and copilots to external tools and data sources. |
| **Normative Reference** | A technical standard explicitly cited as indispensable for the application of another Recommendation. |
| **Provenance Envelope** | Standardized metadata wrapper attached to every MCP tool response proving source origin, timestamp/edition, and exact anchors. |
| **RR** | ITU Radio Regulations — binding international treaty governing global radio-frequency spectrum and satellite orbits. |
| **SRS** | Software Requirements Specification as structured by ISO/IEC/IEEE 29148:2018. |
| **SSE** | Server-Sent Events — unidirectional HTTP streaming protocol used for real-time UI updates and MCP Streamable HTTP. |
| **TTL** | Time-To-Live — duration for which a cached API payload remains fresh before revalidation. |

## **7.2 Sub-PathSubpath & VPS Deployment Topology Summary**

* **Deployment URL:**`https://dalibenj.com/portfolio/ask-itu` (mounted under the existing dalibenj.com host without creating a new subdomainDeployment Route: https\://dalibenj.com/portfolio/ask-itu (Streamable HTTP endpoint: https\://dalibenj.com/portfolio/ask-itu/mcp).  
* **DNS** Reuses existing dalibenj.com DNS A/AAAA records pointing to the VPS public IP address& TLS Configuration: No separate DNS subdomain record is required; reuses existing dalibenj.com public DNS and existing automated TLS 1.2/1.3 certificates (via Caddy / Let's Encrypt.  
* **Application Base-Path Configuration:** Frontend build configured with base path `/portfolio/ask-itu/`; FastAPI backend configured with `root_path="/portfolio/ask-itu"` and subpath-aware link generation.  
* **Reverse Proxy Routing (Caddy Example Pattern inside the dalibenj.com site block):**  
  * Apply path-scoped security headers (HSTS, CSP, X-Content-Type-Options) and per-IP rate limitsRoute requests matching /portfolio/ask-itu/mcp\* directly to the MCP server container (mcp-server:8001) with flush\_interval \-1 for real-time streaming.  
  * Use `handle_path /portfolio/ask-itu/mcp*` to strip the prefix and reverse-proxy to `mcp-server:8001/mcp` (or route `/portfolio/ask-itu/mcp` directly) with `flush_interval -1` (streaming enabled)Route /portfolio/ask-itu/api/\* and all frontend static requests under /portfolio/ask-itu\* to the Web Playground service (web-app:8000) configured with ROOT\_PATH=/portfolio/ask-itu and flush\_interval \-1 for SSE chat streaming.  
  * Use `handle_path /portfolio/ask-itu*` to reverse-proxy to `web-app:8000` with `flush_interval -1` for SSE chat streaming and /health checksApply security headers (HSTS, CSP, X-Content-Type-Options) and per-IP rate limits scoped to the subpath.  
  * Ensure root-domain handlers for dalibenj.com remain completely untouchedExpose /portfolio/ask-itu/health for uptime monitoring.  
* **Docker Compose Services (Isolated Project Network `one_itu_net`):**  
  * `mcp-server`: FastMCP Python container mounting `./data/corpus.db:/app/data/corpus.db:ro` and `./data/runtime:/app/data/runtime:rw`.  
  * `web-app`: FastAPI orchestrator \+ static frontend bundle communicating with `http://mcp-server:8001/mcp` over `one_itu_net`.

## **7.3 Version 1.0 Vertical Slice Corpus Checklist**

To keep ingestion verifiable and complete for Version 1.0, the offline CLI (`ingest.py`) shall target:

1. **ITU Radio Regulations (2024 Edition, Volume 1):** Article 5 frequency allocation tables covering **3300–3800 MHz** across Regions 1, 2, and 3, plus all referenced footnotes (including `5.429`, `5.429A`–`5.429F`, `5.430A`, `5.431A`, `5.431B`, `5.432`, `5.432A`, `5.432B`, `5.433`, `5.433A`, `5.434`, `5.435`).  
2. **Public ITU-R & ITU-T Recommendations (15–20 PDFs):** Core IMT-2020 and mid-band coexistence Recommendations (e.g., `ITU-R M.2083`, `ITU-R M.2150`, `ITU-R M.2101`, `ITU-T Y.3100`, `ITU-T Y.3101`, `ITU-T Y.3102`, `ITU-T Y.3104`, `ITU-T Y.3110`, `ITU-T Y.3111`, `ITU-T Y.3150`) deliberately including active documents that retain normative references to superseded editions so `detect_standard_conflicts` demonstrates verified real-world normative drift.  
3. **Live Public APIs (Full Unbounded Access):** `https://api.datahub.itu.int/v2` and `https://datatracker.ietf.org/api/v1/`.

