# **Software Architecture Description (SAD)**

# **One-ITU Intelligence Gateway**

| Document Attribute | Value |
| :---- | :---- |
| **Document ID** | SAD-OITU-MCP-001 |
| **Version** | 1.0 (Baseline) |
| **Date** | December 29, 2026 |
| **Author / Architect** | Mohamed Ali Ben Jemaa |
| **Entity of Interest (EoI)** | One-ITU Intelligence Gateway (Live Data MCP Bridge, Radio Regulations Clause Translator, Cross-Standard Conflict Mapper & Hosted Web Playground) |
| **Governing Standard** | ISO/IEC/IEEE 42010:2022 (Clause 6 — Specification of an Architecture Description) |
| **Source Requirements** | SRS-OITU-MCP-001, Version 1.1 (ISO/IEC/IEEE 29148:2018) |
| **Deployment Target** | Self-hosted Debian Linux VPS at `https://dalibenj.com/portfolio/ask-itu` |
| **Lifecycle State** | Proposed / Baseline for Version 1.0 Implementation |

# **1\. Architecture Description Identification and Overview (ISO/IEC/IEEE 42010:2022 §6.1)**

## **1.1 Entity of Interest (EoI) and Environment**

The **Entity of Interest (EoI)** is the **One-ITU Intelligence Gateway** (Version 1.0), a read-only, citation-locked agentic intelligence platform and standalone web evaluation portal. It unifies three cross-sectoral telecommunication intelligence capabilities behind a single governed Model Context Protocol (MCP) server:

* **Suite A — Live Data MCP Bridge (ITU-D / Cross-Sector):** Real-time retrieval, ISO-3 country normalization, caching, and error sanitization over public ICT indicators and standards liaison feeds.  
* **Suite B — Radio Regulations Clause Translator (ITU-R):** Deterministic lookup and citation-locked plain-language structuring of binding ITU Radio Regulations Article 5 allocations and footnotes.  
* **Suite C — Cross-Standard Conflict Mapper (ITU-T / ITU-R):** Directed normative citation graph traversal detecting superseded references, version drift, and diverging technical term definitions across public ITU Recommendations.

The EoI operates within a **single-node Debian Linux Virtual Private Server (VPS)** environment shared with existing personal web applications under `dalibenj.com`. It is exposed publicly as a self-contained web application and remote MCP server strictly under the path prefix https\://dalibenj.com/portfolio/ask-itu, with zero navigation links back to `dalibenj.com`. External environmental dependencies consist solely of public unauthenticated REST APIs ([ITU DataHub Public API v2](https://api.datahub.itu.int/v2) and [IETF Datatracker Public API v1](https://datatracker.ietf.org/api/v1/)), a configurable external LLM inference API for the hosted web playground, and offline public ITU PDF publications ingested prior to deployment.

## **1.2 Purpose and Intended Use of This Architecture Description**

This Architecture Description (AD) translates the functional, interface, data, performance, security, usability, and visual identity requirements of `SRS-OITU-MCP-001` (v1.1) into a coherent, verifiable technical design. It serves three concrete purposes:

* **Implementation Blueprint:** Guides containerization, Python FastMCP server engineering, SQLite/NetworkX data modeling, Caddy path-prefix routing, and frontend implementation.  
* **Technical Evaluation Artifact:** Demonstrates enterprise AI architecture discipline, responsible AI guardrails, and standards compliance to ITU Information Services Department (ISD) reviewers and technical peers.  
* **Evolution Baseline:** Establishes explicit correspondences and Architecture Decision Records (ADRs) so the bounded v1 vertical slice (IMT / 5G mid-band 3300–3800 MHz and 15–20 public Recommendations) can expand to larger corpora without architectural rework.

## **1.3 Standards Conformance Statement**

This document conforms to **ISO/IEC/IEEE 42010:2022 Clause 6** by explicitly identifying the Entity of Interest and overview (§6.1), stakeholders (§6.2), stakeholder perspectives (§6.3), concerns (§6.4), architecture aspects (§6.5), architecture viewpoints (§6.6), architecture views and view components (§6.7–§6.8), cross-view correspondences and consistency rules (§6.9), and architecture decisions with recorded rationale (§6.10).

# **2\. Stakeholders, Perspectives, and Concerns (ISO/IEC/IEEE 42010:2022 §6.2–§6.4)**

## **2.1 Stakeholders (§6.2)**

| ID | Stakeholder Class | Role & Interest in the Entity of Interest |
| :---- | :---- | :---- |
| **STK-01** | **Hiring Panel & Executive Reviewers** | CIO, ISD managers, HR screeners, and senior advisors evaluating enterprise AI readiness, governance rigor, and ITU domain alignment in a brief browser session. |
| **STK-02** | **AI & Platform Engineers** | Technical evaluators and external developers inspecting MCP schemas, connecting external MCP clients (e.g., Claude Desktop, VS Code, Copilot Studio), and auditing repository engineering quality. |
| **STK-03** | **Telecom & Policy Analysts** | Domain practitioners verifying live connectivity indicators, interpreting Radio Regulations Article 5 footnotes, and checking normative standard currency. |
| **STK-04** | **System Administrator / Owner** | Sole developer and VPS operator responsible for build reproducibility, container isolation, uptime, security hardening, and LLM API cost control. |
| **STK-05** | **Institutional Identity & Legal Compliance Interest** | Represents ITU brand protection and UN Responsible AI governance norms ensuring the prototype harmonizes visually with ITU aesthetics while unambiguously avoiding impersonation or misleading legal advice. |

## **2.2 Stakeholder Perspectives (§6.3)**

In accordance with ISO/IEC/IEEE 42010:2022, stakeholder concerns are grouped into five intentional Stakeholder Perspectives that organize viewpoint selection:

| ID | Perspective Name | Associated Stakeholders | Core Framing Question |
| :---- | :---- | :---- | :---- |
| **PER-01** | **Executive Governance & Rapid Value** | STK-01, STK-05 | Can a reviewer verify cross-sectoral "Ask ITU AI" utility, transparency, and responsible AI governance in one click without setup? |
| **PER-02** | **Enterprise AI Integration & Interoperability** | STK-02, STK-01 | Does the gateway follow open MCP standards, clean API abstraction, and reusable enterprise architecture patterns? |
| **PER-03** | **Regulatory Fidelity & Data Provenance** | STK-03, STK-01, STK-05 | Are every metric, treaty clause, and conflict finding deterministically grounded, auditable, and bounded against hallucination? |
| **PER-04** | **Solo VPS Operations, Security & FinOps** | STK-04, STK-02 | Can the system run reliably within 1024 MB RAM / 2 GB disk on a shared VPS under `/portfolio/ask-itu` without risking abuse, downtime, or root-site interference? |
| **PER-05** | **Institutional Presentation & Non-Impersonation** | STK-05, STK-01, STK-04 | Does the standalone interface feel institutionally polished and accessible while strictly respecting ITU emblem protection and remaining isolated from `dalibenj.com`? |

## **2.3 Architecture Concerns (§6.4)**

| Concern ID | Concern Statement | Perspectives | Traced SRS Requirements |
| :---- | :---- | :---- | :---- |
| **CON-01** | **Cross-Sectoral "One-ITU" Unification:** Combine live ITU-D data, binding ITU-R clauses, and ITU-T/R normative graphs behind one coherent gateway. | PER-01, PER-02 | REQ-FN-101–105, REQ-FN-201–204, REQ-FN-301–304 |
| **CON-02** | **Zero-Hallucination Groundedness & Auditability:** Guarantee every output carries verifiable provenance metadata, exact anchors, and explicit out-of-slice refusals. | PER-03, PER-01 | REQ-FN-001, REQ-FN-004, REQ-FN-205, REQ-FN-403, REQ-SC-004 |
| **CON-03** | **Protocol Interoperability & Dual Transport:** Support both remote Streamable HTTP (`/portfolio/ask-itu/mcp`) and local `stdio` for unmodified MCP clients and internal playground orchestration. | PER-02 | REQ-SW-003, REQ-FN-401, REQ-SC-001, REQ-QA-009 |
| **CON-04** | **Upstream API Fragility & Context Bloat:** Shield agents from ITU DataHub plain-text crashes, nested payloads, and rate limits via validation, caching, truncation, and stale fallback. | PER-02, PER-04 | REQ-SW-001, REQ-SW-002, REQ-FN-002, REQ-FN-003, REQ-FN-106, REQ-QA-001 |
| **CON-05** | **Deterministic Corpus & Graph Integrity:** Guarantee reproducible PDF ingestion, immutable runtime treaty storage, and accurate detection of superseded references. | PER-03, PER-04 | REQ-SW-005, REQ-SW-006, REQ-FN-305, REQ-DB-001–003 |
| **CON-06** | **Sub-Path Containment & Host Isolation:** Deploy cleanly at `https://dalibenj.com/portfolio/ask-itu` without disrupting existing `dalibenj.com` apps or leaking root links. | PER-04, PER-05 | REQ-UI-001, REQ-CM-001, REQ-CM-004, REQ-DC-001, REQ-DC-010 |
| **CON-07** | **Resource, Latency & Concurrency Discipline:** Meet `<= 150 ms` p95 local latency, `<= 200 ms` cached API latency, 10 concurrent sessions, `<= 1024 MB` RAM, and `<= 2 GB` disk on a single VPS. | PER-04 | REQ-HW-001, REQ-HW-002, REQ-PF-001–005, REQ-DC-002 |
| **CON-08** | **Security Hardening & Public Demo Cost Control:** Prevent SSRF, SQLi, prompt injection, secret leakage, and runaway LLM bills on an unauthenticated public URL. | PER-04, PER-01 | REQ-CM-002, REQ-CM-005, REQ-SC-003, REQ-QA-004–007 |
| **CON-09** | **Zero-Friction Reviewer Experience & Demo Continuity:** Deliver one-click Hero Queries, live tool traces, interactive conflict graphs, and cached replay resilience if LLM quota drops. | PER-01, PER-03 | REQ-UI-002–006, REQ-FN-402, REQ-FN-404, REQ-US-001, REQ-US-003 |
| **CON-10** | **ITU-Harmonized Aesthetics & Anti-Impersonation:** Align colors, typography, and WCAG 2.1 AA accessibility with ITU web style while strictly banning ITU/UN emblems and displaying unofficial PoC badges. | PER-05, PER-01 | REQ-US-002, REQ-US-004, REQ-DC-006–009 |
| **CON-11** | **Maintainability & Single-Command Reproducibility:** Keep tool suites modular, tested, read-only, and deployable via `docker compose up -d`. | PER-04, PER-02 | REQ-DC-003–005, REQ-QA-002, REQ-QA-008 |

# **3\. Architecture Aspects (ISO/IEC/IEEE 42010:2022 §6.5)**

Architecture Aspects capture cross-cutting system characteristics that span multiple views and refine traceability between concerns and design elements:

| Aspect ID | Aspect Name | Cross-Cutting Architectural Characteristic | Views Reflecting This Aspect |
| :---- | :---- | :---- | :---- |
| **ASP-01** | **Citation-Locked Provenance** | Every MCP response wraps payloads in a mandatory `provenance` envelope; UI synthesis validates inline anchors against current-turn tool outputs; out-of-slice queries explicitly return `NOT_FOUND`. | VW-02, VW-03, VW-04, VW-06, VW-07 |
| **ASP-02** | **Read-Only & Least-Privilege Governance** | All MCP tools declare `readOnlyHint: true`; `corpus.db` is mounted `:ro`; containers run non-root with dropped capabilities; zero write operations exist against external systems. | VW-02, VW-03, VW-05, VW-06 |
| **ASP-03** | **Sub-Path Containment (`/portfolio/ask-itu`)** | Reverse proxy path stripping/routing, frontend `base` path, FastAPI `root_path`, CORS origin enforcement, and zero-return navigation rules keep the application self-contained on `dalibenj.com`. | VW-01, VW-05, VW-06, VW-07 |
| **ASP-04** | **Resilient Degradation & FinOps Protection** | Layered defenses—SQLite TTL cache, `STALE_FALLBACK`, per-IP rate limits, daily global LLM spend caps, and deterministic `CACHED_REPLAY` snapshots—preserve demo availability under fault or quota stress. | VW-03, VW-04, VW-05, VW-06 |
| **ASP-05** | **Institutional Visual Harmony Without Impersonation** | ITU-aligned cyan/blue/navy design tokens and WCAG 2.1 AA document layout paired with strict prohibition of protected ITU/UN emblems and a persistent unofficial PoC header badge. | VW-07, VW-06 |
| **ASP-06** | **Dual-Transport MCP Portability** | Clean decoupling of core tool logic from transport framing allows identical execution over VPS Streamable HTTP (`/portfolio/ask-itu/mcp`) and workstation `stdio`. | VW-01, VW-02, VW-04, VW-05 |

# **4\. Architecture Viewpoint Library (ISO/IEC/IEEE 42010:2022 §6.6)**

Seven Architecture Viewpoints are defined to frame all identified Perspectives, Concerns, and Aspects without redundancy:

| Viewpoint ID | Viewpoint Name | Framed Perspectives & Concerns | Model Kinds & Conventions Used | Analytical / Verification Operations |
| :---- | :---- | :---- | :---- | :---- |
| **VP-01** | **Context & Environment Viewpoint** | PER-01, PER-02, PER-04 / CON-01, CON-03, CON-06 | C4 System Context Diagram (ASCII/Mermaid); External Interface Contract Table | Verify system boundaries, external protocol dependencies, and strict read-only outbound directionality. |
| **VP-02** | **Functional & Logical Decomposition Viewpoint** | PER-01, PER-02, PER-03 / CON-01, CON-02, CON-03, CON-11 | Layered Component Diagram; Module Tree; MCP Tool & Provenance Schema Catalog | Check modular separation across Suites A/B/C, single provenance middleware enforcement, and protocol compliance. |
| **VP-03** | **Information & Data Persistence Viewpoint** | PER-03, PER-04 / CON-02, CON-05, CON-07 | Dual-Database Separation Diagram; Relational/FTS5/Graph Schema Tables; Offline ETL Pipeline Spec | Validate RO/RW isolation, foreign-key integrity, WAL concurrency, and reproducible `ingest.py` extraction. |
| **VP-04** | **Runtime, Concurrency & Streaming Viewpoint** | PER-01, PER-02, PER-04 / CON-04, CON-07, CON-09 | End-to-End Sequence Flow; Caching & Degradation State Table; Latency/Memory Budget Allocation | Analyze p95 latency paths, non-blocking async I/O, SSE streaming flush behavior, and graceful fallback states. |
| **VP-05** | **Deployment & VPS Infrastructure Viewpoint** | PER-04 / CON-06, CON-07, CON-11 | Container & Reverse Proxy Topology Diagram; Sub-Path Routing Table; Docker Compose Resource Spec | Inspect Caddy `handle_path` isolation, unbuffered streaming, internal Docker bridge exposure, and 1024 MB RAM cap. |
| **VP-06** | **Security, Privacy & Governance Viewpoint** | PER-04, PER-01, PER-03 / CON-02, CON-04, CON-08 | Trust Boundary & Threat Mitigation Matrix; Rate-Limit, Spend-Cap & HTTP Header Policy Table | Audit OWASP API/LLM controls, SSRF allowlist, non-root execution, secret management, and anonymized audit logs. |
| **VP-07** | **Presentation & Institutional Identity Viewpoint** | PER-05, PER-01 / CON-06, CON-09, CON-10 | Three-Pane & Mobile Layout Blueprint; Design Token & WCAG Contrast Table; Anti-Impersonation Checklist | Verify visual harmony with ITU palette, absence of protected emblems, persistent unofficial badge, and zero links to `dalibenj.com`. |

# **5\. Architecture Views and View Components (ISO/IEC/IEEE 42010:2022 §6.7–§6.8)**

## **5.1 View 1: Context & Environment View (`VW-01`, governed by `VP-01`)**

### **View Component `VC-01.1`: System Context Diagram**

```
+---------------------------+          +----------------------------------+
| Web Browser (Reviewers,   |          | External MCP Clients             |
| Analysts, Hiring Panel)   |          | (Claude Desktop, VS Code,        |
+-------------+-------------+          |  Copilot Studio, Custom Agents)  |
              | HTTPS (HTML/SSE/JSON)  +----------------+-----------------+
              | /portfolio/ask-itu/*                    | HTTPS Streamable HTTP
              v                                         | /portfolio/ask-itu/mcp
+=======================================================v===================+
|  HOST VPS (Debian Linux) — Existing Caddy Reverse Proxy (dalibenj.com)   |
|  +---------------------------------------------------------------------+ |
|  |         ENTITY OF INTEREST: One-ITU Intelligence Gateway            | |
|  |  [Web UI + Playground Orchestrator] <--MCP--> [One-ITU MCP Server]  | |
|  |  [SQLite corpus.db (RO) + NetworkX]   [SQLite runtime.db (WAL RW)]  | |
|  +------+------------------------+---------------------------+---------+ |
+=========|========================|===========================|===========+
          | HTTPS (LLM Tool Calls) | HTTPS (GET, Allowlisted)  | Offline CLI
          v                        v                           ^
+-------------------+  +-----------------------------+  +------------------+
| External LLM API  |  | Public Upstream REST APIs   |  | Public ITU PDFs  |
| (Provider-Agnostic|  | - api.datahub.itu.int/v2    |  | - RR 2024 Art. 5 |
|  OpenAI-compat)   |  | - datatracker.ietf.org/api  |  | - ITU-R/T Recs   |
+-------------------+  +-----------------------------+  +------------------+
```

### **View Component `VC-01.2`: External Interface Contract Summary**

| Boundary Interface | Direction | Protocol & Format | Auth / Trust Posture | Architectural Contract |
| :---- | :---- | :---- | :---- | :---- |
| **Browser \<-\> Web Playground** | Inbound | HTTPS (TLS 1.2/1.3), Static SPA, REST JSON, SSE | Public unauthenticated; per-IP rate limited | Mounted strictly at `https://dalibenj.com/portfolio/ask-itu`; streams live MCP tool events and graph payloads. |
| **External MCP Client \<-\> MCP Server** | Inbound | HTTPS Streamable HTTP (`/portfolio/ask-itu/mcp`) or local `stdio`, JSON-RPC 2.0 | Public read-only; per-IP rate limited | Full MCP tool discovery and invocation; zero write operations (`readOnlyHint: true`). |
| **MCP Server \-\> ITU DataHub v2** | Outbound | HTTPS GET, JSON (`httpx` async) | Unauthenticated public API; strict domain allowlist | 10 s timeout, max 1 retry on 5xx, defensive parser for plain-text runtime errors, SQLite TTL cache (6–24 h). |
| **MCP Server \-\> IETF Datatracker v1** | Outbound | HTTPS GET, JSON (`Accept: application/json`) | Unauthenticated public API; strict domain allowlist | 10 s timeout, pagination capped, SQLite TTL cache (1 h) for ITU liaison statements. |
| **Orchestrator \-\> External LLM API** | Outbound | HTTPS POST, streaming JSON tool-calling | Bearer API key injected via server .env only | Provider-agnostic adapter; guarded by per-IP turn limits and global daily spend/token ceiling with `CACHED_REPLAY` fallback. |
| **Offline `ingest.py` \<- Public ITU PDFs** | Offline Build-Time | Local filesystem PDFs via PyMuPDF (`fitz`) | Trusted operator-curated public files | Deterministic regex/table extraction into versioned `corpus.db`; never executed on public runtime requests. |

## **5.2 View 2: Functional & Logical Decomposition View (`VW-02`, governed by `VP-02`)**

### **View Component `VC-02.1`: Layered & Modular Component Architecture**

```
+-----------------------------------------------------------------------------+
| PRESENTATION LAYER (Static SPA — served under /portfolio/ask-itu/)          |
|  [Header & Unofficial Badge] [Hero Prompt Bar] [MCP Connect Drawer]         |
|  [Pane 1: Cited Chat]   [Pane 2: MCP Trace & JSON]   [Pane 3: Conflict Graph]|
+--------------------------------------+--------------------------------------+
                                       | HTTPS /api/chat/stream (SSE) & /api/graph
+--------------------------------------v--------------------------------------+
| ORCHESTRATION & WEB BACKEND LAYER (FastAPI — web-app container, port 8000)  |
|  [Base-Path & Rate-Limit Middleware]  [Daily Spend Guard & Replay Manager]  |
|  [Provider-Agnostic LLM Adapter] <--> [Standard MCP Streamable HTTP Client] |
|  [Citation Anchor Post-Validator]     [SSE Event Stream Multiplexer]        |
+--------------------------------------+--------------------------------------+
                                       | Internal HTTP POST/GET (one_itu_net)
                                       | http://mcp-server:8001/mcp (JSON-RPC 2.0)
+--------------------------------------v--------------------------------------+
| MCP GATEWAY & GOVERNANCE LAYER (FastMCP — mcp-server container, port 8001)  |
|  [Transport Layer: Streamable HTTP & stdio]                                 |
|  [Shared Middleware: Pydantic v2 Validator | Provenance Envelope Builder |  |
|   16 KB Payload Truncator | Anonymized Audit Logger]                        |
|  +-----------------------+-----------------------+------------------------+ |
|  | Suite A: Live Data    | Suite B: RR Translator| Suite C: Conflict Map  | |
|  | - ISO-3 Normalizer    | - Art. 5 Band Lookup  | - NetworkX DiGraph     | |
|  | - DataHub v2 Client   | - Footnote Resolver   | - Drift/Superseded Scan| |
|  | - IETF Liaison Client | - FTS5 Search Engine  | - Term Diff Comparator | |
|  | - Cache & Fallback    | - Anchor Explainer    | - Subgraph JSON Builder| |
|  +-----------+-----------+-----------+-----------+------------+-----------+ |
+--------------|-----------------------|------------------------|-------------+
               v                       v                        v
   +-----------------------+   +-----------------------------------------+
   | runtime.db (SQLite RW)|   | corpus.db (SQLite RO + FTS5)            |
   | - api_cache (TTL)     |   | - rr_allocations, rr_footnotes, FTS5    |
   | - audit_log (90d)     |   | - standards_nodes, citation_edges, terms|
   | - demo_replays        |   +--------------------^--------------------+
   +-----------------------+                        | Built offline
                                        +-----------+-----------+
                                        | ingest.py (Offline CLI)|
                                        | PyMuPDF + Regex + Check|
                                        +-----------------------+
```

### **View Component `VC-02.2`: Logical Repository & Module Structure**

| Module Path | Architectural Layer | Primary Responsibility |
| :---- | :---- | :---- |
| `src/mcp_server/app.py` | MCP Gateway | Initializes FastMCP server, registers Suites A/B/C with `readOnlyHint: true`, supports both `stdio` and Streamable HTTP transports. |
| `src/mcp_server/governance.py` | Shared Middleware | Enforces Pydantic v2 schemas, wraps all tool results in the Provenance Envelope, truncates payloads at `<= 16 KB`, writes anonymized `audit_log` rows. |
| `src/mcp_server/suites/live_data.py` | Suite A | Implements ITU DataHub v2 and IETF Datatracker tools, ISO 3166-1 alpha-3 resolver, TTL caching, and `STALE_FALLBACK` error sanitization. |
| `src/mcp_server/suites/radio_regs.py` | Suite B | Queries `rr_allocations`, `rr_footnotes`, and `rr_clauses_fts`; enforces explicit out-of-slice `NOT_FOUND` boundaries. |
| `src/mcp_server/suites/conflict_mapper.py` | Suite C | Loads `standards_nodes` and `citation_edges` into an in-memory NetworkX `DiGraph` at startup; detects superseded references, version drift, and term divergences. |
| `src/ingest/ingest.py` | Offline Ingestion CLI | Parses curated Radio Regulations and Recommendation PDFs via PyMuPDF and deterministic regexes; validates foreign keys; emits build verification report. |
| `src/web_app/main.py` | Web Orchestrator | FastAPI app configured with `root_path="/portfolio/ask-itu"`, serves SPA assets, runs standard MCP client orchestration, streams SSE progress events, enforces LLM spend caps and `CACHED_REPLAY`. |
| `src/web_app/llm_adapter.py` | LLM Abstraction | Provider-agnostic async tool-calling interface configured via environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`). |
| `frontend/` | Presentation Layer | Lightweight SPA built with Vite base path `/portfolio/ask-itu/`, ITU-harmonized design tokens, 3-pane synchronized workspace, and interactive graph viewer. |

### **View Component `VC-02.3`: MCP Tool Catalog & Unified Provenance Envelope**

Every tool below is read-only (`readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`) and returns `{ "data": {...}, "truncated": bool, "total_available": int, "provenance": { "source_system", "document_or_endpoint", "edition_or_fetched_utc", "exact_anchors", "cache_status", "verification_status" } }`:

| Suite | MCP Tool Name | Inputs (Validated via Pydantic v2) | Deterministic Output Summary |
| :---- | :---- | :---- | :---- |
| **A** | `search_ict_indicators` | `query: str`, `topic: Optional[str]`, `limit: int (<= 20)` | Ranked ITU DataHub indicator codes, names, units, and brief descriptions. |
| **A** | `get_country_indicator_series` | `country: str`, `indicator_code: str`, `start_year?: int`, `end_year?: int` | Normalized ISO-3 code \+ chronological `(year, value, unit, note)` tuples. |
| **A** | `compare_countries_connectivity` | `countries: list[str] (2..6)`, `indicator_codes: list[str] (1..5)` | Latest aligned observations per country with explicit year-mismatch and gap flags (zero silent interpolation). |
| **A** | `get_indicator_methodology` | `indicator_code: str` | Official ITU indicator definition, measurement unit, scope, and methodology caveats. |
| **A** | `search_itu_liaison_statements` | `query?: str`, `study_group?: str`, `action_required?: bool`, `since_date?: str` | Structured IETF-to-ITU liaison records with sender/receiver, deadlines, action flags, and official URLs. |
| **B** | `lookup_rr_article_allocation` | `freq_start_mhz: float`, `freq_end_mhz?: float`, `region?: "1"|"2"|"3"|"All"` | Intersecting Article 5 allocation rows, primary (UPPERCASE) and secondary services, and footnote IDs. |
| **B** | `resolve_rr_footnote` | `footnote_ids: list[str] (1..15)` | Verbatim 2024 Edition footnote text, source page anchor, listed countries, and cross-referenced footnotes/Resolutions. |
| **B** | `search_rr_clauses` | `query: str`, `country?: str`, `limit: int (<= 15)` | Ranked FTS5 matches over ingested Radio Regulations footnotes and clauses. |
| **B** | `explain_clause_with_anchors` | `footnote_id: str` | Structured regulatory decomposition (`binding_scope`, `affected_services`, `geographic_applicability`, `technical_conditions`, `cited_anchors`) strictly anchored to verbatim text. |
| **C** | `trace_normative_refs` | `doc_id: str`, `depth: int (1..3)` | Outbound normative references and inbound citing docs with edition dates and publication status. |
| **C** | `detect_standard_conflicts` | `doc_ids: list[str] (1..10)` | Itemized conflict list categorized as `SUPERSEDED_REFERENCE`, `VERSION_DRIFT`, or `UNRESOLVED_REFERENCE`. |
| **C** | `compare_term_definitions` | `term: str` | Verbatim definitions across all ingested Recommendations with exact clause anchors and divergence notes. |
| **C** | `get_conflict_subgraph` | `doc_ids: list[str]`, `depth: int (1..2)` | Graph JSON (`nodes` with status/sector; `edges` with ref type and conflict severity) for UI rendering. |

## **5.3 View 3: Information & Data Persistence View (`VW-03`, governed by `VP-03`)**

### **View Component `VC-03.1`: Dual-Database Physical Isolation Pattern**

To enforce immutability of treaty/standards knowledge while allowing concurrent runtime caching and observability without external database servers, storage is split into two physically separate SQLite 3 files plus one startup-hydrated in-memory graph:

* **`data/corpus.db` (Read-Only Runtime Mount `:ro`):** Produced exclusively offline by `ingest.py`. Opened by `mcp-server` with SQLite URI `file:/app/data/corpus.db?mode=ro&immutable=1`. Contains zero runtime writes and eliminates lock contention on local knowledge lookups.  
* **In-Memory `NetworkX.DiGraph`:** Hydrated once at `mcp-server` startup from `standards_nodes` and `citation_edges` (\~20–100 nodes in v1, under 5 MB RAM), enabling sub-millisecond multi-hop conflict and cycle analysis.  
* **`data/runtime/runtime.db` (Writable Mount `:rw`, WAL Mode):** Opened with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;`. Shared cleanly across `mcp-server` (API TTL cache and anonymized `audit_log`) and `web-app` (`demo_replays` and daily spend counters).

### **View Component `VC-03.2`: Logical Data Schema & Integrity Constraints**

| Database | Table | Primary & Foreign Keys | Indexes & Integrity Rules |
| :---- | :---- | :---- | :---- |
| `corpus.db` | `rr_allocations` | PK: id | Composite index on `(freq_start_mhz, freq_end_mhz, region)`; stores `services_json`, `footnote_ids_json`, `edition`, `source_page`. |
| `corpus.db` | `rr_footnotes` | PK: footnote\_id (e.g., 5.430A) | Unique normalized ID; stores `verbatim_text`, `countries_json`, `cross_refs_json`, `edition`, `source_page`. |
| `corpus.db` | `rr_clauses_fts` | Virtual FTS5 table | Tokenizes `footnote_id`, `verbatim_text`, `countries_json` using Porter/unicode61 tokenizer for fast lexical lookup. |
| `corpus.db` | `standards_nodes` | PK: doc\_id (e.g., ITU-T Y.3100); nullable FK superseded\_by \-\> standards\_nodes(doc\_id) | Check constraint on `status IN ('In Force', 'Superseded', 'Withdrawn', 'External')` and `sector IN ('ITU-R', 'ITU-T', 'ITU-D', 'External')`. |
| `corpus.db` | `citation_edges` | PK: id; FK source\_doc\_id, target\_doc\_id \-\> standards\_nodes(doc\_id) | `PRAGMA foreign_keys=ON`; indexed on `(source_doc_id)` and `(target_doc_id)`; stores `cited_edition`, `ref_type`, `source_section`, `excerpt`. |
| `corpus.db` | `term_definitions` | PK: id; FK doc\_id \-\> standards\_nodes(doc\_id) | Indexed on `term_normalized`; stores `term_display`, `clause_ref`, `definition_text`. |
| `runtime.db` | `api_cache` | PK: cache\_key (SHA-256 of endpoint \+ normalized params) | Indexed on `expires_at_utc`; retains expired entries for `STALE_FALLBACK` up to 7 days before periodic cleanup. |
| `runtime.db` | `audit_log` | PK: id | Indexed on `timestamp_utc`; stores `session_hash` (salted SHA-256, no raw IP/PII), `tool_name`, `latency_ms`, `cache_status`, `verification_status`, `error_code`; auto-pruned at 90 days. |
| `runtime.db` | `demo_replays` | PK: prompt\_id | Stores verified JSON SSE event transcripts (`events_json`, `captured_at_utc`) for all preloaded Hero Queries. |

### **View Component `VC-03.3`: Offline Corpus Ingestion Pipeline (`ingest.py`)**

1. **Manifest Loading:** Reads a version-controlled `corpus_manifest.yaml` listing each curated v1 PDF (Radio Regulations 2024 Volume 1 Article 5 pages covering 3300–3800 MHz, plus 15–20 public ITU-R M-series and ITU-T Y.3100-series PDFs) along with authoritative publication status (`In Force` / `Superseded` / `Withdrawn`) and official ITU URLs.  
2. **Deterministic Extraction:** Uses PyMuPDF (`fitz`) to extract page-anchored text blocks. Applies compiled regular expressions for Article 5 frequency bounds, footnote identifiers (`5\.\d{3}[A-Z]?`), normative reference clauses (`ITU-[RT]\s+[A-Z]\.\d+(?:\.\d+)?`), and Clause 3 ("Terms and definitions") blocks.  
3. **Integrity & Verification Pass:** Builds a temporary SQLite file (`corpus.build.db`) with `PRAGMA foreign_keys=ON`, verifies zero orphan edges, confirms at least two `SUPERSEDED_REFERENCE` edges exist in the v1 vertical slice, populates `rr_clauses_fts`, runs `PRAGMA integrity_check`, and atomically promotes `corpus.build.db` to `corpus.db` while emitting a Markdown/JSON build summary.

## **5.4 View 4: Runtime, Concurrency & Streaming Behavior View (`VW-04`, governed by `VP-04`)**

### **View Component `VC-04.1`: End-to-End Hero Query Execution Sequence**

1. **User Action:** Reviewer opens `https://dalibenj.com/portfolio/ask-itu` and clicks the preloaded **Hero Query** (comparing 5G mid-band adoption in Kenya vs. Morocco, translating Article 5 3400–3600 MHz footnotes, and auditing linked ITU-R/ITU-T normative references).  
2. **Stream Initialization (`<= 500 ms`):** Browser opens an SSE stream to `POST /portfolio/ask-itu/api/chat/stream`. Caddy forwards the request unbuffered (`flush_interval -1`) to `web-app:8000`.  
3. **Rate & Spend Guard:** `web-app` validates per-IP limit (10 turns/min) and checks daily global LLM token budget. If the LLM provider is unreachable or daily budget is exhausted, `web-app` seamlessly streams the stored snapshot from `demo_replays` flagged with `mode: "CACHED_REPLAY"`.  
4. **MCP Discovery & Multi-Tool Orchestration:** Using the standard MCP Streamable HTTP client against `http://mcp-server:8001/mcp`, `web-app` invokes tools requested by the LLM in parallel where independent:  
   * Suite A: `compare_countries_connectivity(["Kenya", "Morocco"], [...])` \+ `search_itu_liaison_statements(...)`  
   * Suite B: `lookup_rr_article_allocation(3400, 3600, "1")` \+ `resolve_rr_footnote(["5.430A", "5.431B"])`  
   * Suite C: `detect_standard_conflicts(["ITU-R M.2083", "ITU-T Y.3100", ...])` \+ `get_conflict_subgraph(...)`  
5. **Real-Time Multi-Pane Streaming:** For every tool invocation, `web-app` immediately emits `tool_start` and `tool_result` SSE events (updating **Pane 2: MCP Trace & Provenance Inspector**) and a `graph_update` event (rendering **Pane 3: Interactive Conflict Graph**).  
6. **Citation-Locked Synthesis:** The LLM synthesizes the final response strictly from returned tool outputs. A lightweight post-validator checks that inline anchors match `exact_anchors` emitted in the current turn before streaming `answer_token` chunks to **Pane 1** and terminating with `done`.

### **View Component `VC-04.2`: Caching, Fault Tolerance & Degradation State Matrix**

| Fault / Runtime Scenario | Architectural Response | Provenance / UI Indicator |
| :---- | :---- | :---- |
| **Local Suite B/C Query (Normal)** | Direct read-only SQLite/FTS5 or NetworkX lookup | `cache_status: "LOCAL_CORPUS"`, `verification_status: "VERIFIED_EXACT"` |
| **Suite A Query Within TTL** | Served directly from `runtime.db.api_cache` without external call | `cache_status: "CACHE_HIT"` (`<= 200 ms` p95) |
| **Upstream API 5xx / Timeout / Plain-Text Crash** | Retry once on 5xx (max 10 s timeout); if still failing, serve expired `api_cache` payload if present | `cache_status: "STALE_FALLBACK"` \+ non-blocking yellow UI banner |
| **Upstream Failure with Empty Cache** | Return clean JSON-RPC tool result with sanitized message (zero stack traces); Suites B & C continue unaffected | `verification_status: "NOT_FOUND"`, `error_code: "UPSTREAM_UNAVAILABLE"` |
| **Query Outside v1 Corpus Slice** | Explicit refusal returning exact v1 coverage bounds (Art. 5 3300–3800 MHz, indexed Rec list) | `verification_status: "NOT_FOUND"` (zero fabricated treaty text) |
| **External LLM Quota Exceeded / Outage** | Preloaded Hero Queries fall back to `runtime.db.demo_replays`; custom prompts display polite quota notice while `/portfolio/ask-itu/mcp` remains 100% live | Prominent UI pill: `CACHED REPLAY MODE (LIVE MCP STILL ACTIVE)` |

### **View Component `VC-04.3`: Concurrency, Latency & Memory Budget Allocation**

| Component | Target Latency / Concurrency | Hard Memory Limit (Docker) | Design Mechanism |
| :---- | :---- | :---- | :---- |
| `mcp-server` (FastMCP \+ uvicorn) | `<= 150 ms` p95 (Suites B/C); `<= 200 ms` p95 (cached Suite A); 10+ concurrent async requests | **512 MB RAM** (0.75 vCPU) | Async `httpx.AsyncClient` connection pool, read-only SQLite immutable URI, preloaded in-memory NetworkX graph. |
| `web-app` (FastAPI \+ SPA assets) | `<= 1.5 s` initial SPA load; `<= 500 ms` SSE stream start; 10 concurrent SSE streams | **384 MB RAM** (0.75 vCPU) | Pre-built gzipped static frontend, async SSE generators, bounded in-memory session state. |
| Host OS / Caddy Overhead Share | Negligible proxy overhead (`< 5 ms`) | **\<= 128 MB headroom** | Total steady-state system footprint remains safely under the **1024 MB RAM / 2 vCPU / 2 GB disk** ceiling (`REQ-HW-001`, `REQ-HW-002`). |

## **5.5 View 5: Deployment & VPS Infrastructure View (`VW-05`, governed by `VP-05`)**

### **View Component `VC-05.1`: VPS Container & Reverse Proxy Topology**

```
Internet (HTTPS :443 / HTTP :80 -> 301)
                 |
                 v
+------------------------------------------------------------------------+
| Debian Linux VPS Host (Existing dalibenj.com DNS A/AAAA & Caddy Proxy) |
|                                                                        |
|  Caddy Site Block: dalibenj.com                                        |
|   |-- /portfolio/ask-itu/mcp*  ---> [rate-limit + headers + flush -1]  |
|   |                                   -> 127.0.0.1:18001 (mcp-server)  |
|   |-- /portfolio/ask-itu*      ---> [rate-limit + headers + flush -1]  |
|   |                                   -> 127.0.0.1:18000 (web-app)     |
|   |-- /* (all other paths)     ---> Existing dalibenj.com site (UNTOUCHED)
|                                                                        |
|  Docker Compose Stack (Isolated Bridge Network: one_itu_net)           |
|   +-------------------------------+  +------------------------------+  |
|   | Container: web-app            |  | Container: mcp-server        |  |
|   | User: non-root (uid 10001)    |  | User: non-root (uid 10001)   |  |
|   | Bound: 127.0.0.1:18000 -> 8000|  | Bound: 127.0.0.1:18001->8001 |  |
|   | Env: ROOT_PATH=/portfolio/... |  | Mount: corpus.db (:ro)       |  |
|   |      MCP_URL=http://mcp-server|  | Mount: runtime/  (:rw)       |  |
|   |      :8001/mcp                |  | Health: GET /health          |  |
|   +---------------+---------------+  +--------------+---------------+  |
|                   +--------- one_itu_net -----------+                  |
+------------------------------------------------------------------------+
```

### **View Component `VC-05.2`: Sub-Path Routing & Base-Path Matrix**

All public traffic reuses the existing `dalibenj.com` DNS record and Caddy-managed Let's Encrypt TLS certificate without introducing a new subdomain:

| Public URL Pattern (dalibenj.com) | Caddy Directive & Upstream Target | Streaming & Header Behavior |
| :---- | :---- | :---- |
| `https://dalibenj.com/portfolio/ask-itu` | Exact redirect 308 to /portfolio/ask-itu/ (trailing-slash normalization for relative assets) | Standard security headers applied. |
| `https://dalibenj.com/portfolio/ask-itu/mcp*` | `handle_path /portfolio/ask-itu/mcp* -> rewrite to /mcp -> reverse_proxy 127.0.0.1:18001` | `flush_interval -1`; MCP Streamable HTTP headers; 30 req/min per-IP limit. |
| `https://dalibenj.com/portfolio/ask-itu/api/chat/stream` | `handle_path /portfolio/ask-itu* -> reverse_proxy 127.0.0.1:18000` | `flush_interval -1` (SSE unbuffered); 10 turns/min per-IP limit; CORS locked to `https://dalibenj.com`. |
| `https://dalibenj.com/portfolio/ask-itu/api/*` & `/` | `handle_path /portfolio/ask-itu* -> reverse_proxy 127.0.0.1:18000` | Serves Vite SPA (`base: '/portfolio/ask-itu/'`) and FastAPI (`root_path='/portfolio/ask-itu'`). |
| `https://dalibenj.com/portfolio/ask-itu/health` | `handle_path /portfolio/ask-itu* -> reverse_proxy 127.0.0.1:18000/health` | Verifies web-app liveness, MCP reachability, and read-only access to `corpus.db`. |
| All other `dalibenj.com/*` paths | Existing Caddy handlers | 100% untouched; zero routing or asset bleed. |

### **View Component `VC-05.3`: Operational Lifecycle & Container Hardening**

* **Deployment Command:** Single-command startup via `docker compose up -d` driven by `.env` (documented in `.env.example`, excluded from Git).  
* **Auto-Recovery & Probes:** Both containers define `restart: unless-stopped` and Docker `HEALTHCHECK` probes every 30 s against `/health` (3 retries, 5 s timeout).  
* **Port Binding Hygiene:** Host port mappings bind exclusively to `127.0.0.1` (`127.0.0.1:18000:8000` and `127.0.0.1:18001:8001`) so internal ports are unreachable from the public internet.

## **5.6 View 6: Security, Privacy & Governance View (`VW-06`, governed by `VP-06`)**

### **View Component `VC-06.1`: Trust Boundaries & Threat Mitigation Matrix**

| Threat Vector (OWASP API / LLM) | Trust Boundary | Architectural Control |
| :---- | :---- | :---- |
| **SSRF / Arbitrary URL Fetching** | External MCP Client \-\> `mcp-server` | Zero user-supplied URL parameters; outbound HTTP client enforces strict hostname allowlist (`api.datahub.itu.int`, `datatracker.ietf.org`). |
| **SQL Injection** | External Input \-\> SQLite / FTS5 | 100% parameterized SQLite queries; FTS5 query strings sanitized to strip operator injection before binding. |
| **Indirect Prompt Injection** | External API / PDF Text \-\> LLM Orchestrator | Tool outputs are serialized inside delimited structured tool-response blocks clearly separated from immutable system instructions; citation post-validator rejects ungrounded claims. |
| **Data Tampering / Persistence Compromise** | Runtime Container \-\> `corpus.db` | Bind-mounted read-only (`:ro`) \+ SQLite `immutable=1` URI \+ non-root container UID (`10001`) with `cap_drop: [ALL]` and `no-new-privileges: true`. |
| **Secret Exfiltration** | Server Environment \-\> Browser / Logs | LLM API keys exist solely in `web-app` environment variables; never exposed to `mcp-server`, frontend bundles, error payloads, or logs. |
| **Privacy / PII Retention** | Public Users \-\> `runtime.db` | Zero user accounts or cookies required; `audit_log` stores salted daily-rotated session hashes rather than raw client IPs and purges rows after 90 days. |
| **Abuse / Denial-of-Wallet** | Anonymous Public Internet \-\> `/api/chat` | Two-tier rate limiting (per-IP token bucket \+ global daily LLM token/USD cap) with automatic fail-over to zero-cost `CACHED_REPLAY`. |

### **View Component `VC-06.2`: HTTP Security Header, CORS & Rate-Limiting Policy**

| Control | Policy Configuration |
| :---- | :---- |
| **Transport Security** | HTTP `:80` permanent `301` redirect to HTTPS `:443` (TLS 1.2/1.3); `Strict-Transport-Security: max-age=31536000; includeSubDomains`. |
| **Browser Defenses** | `X-Content-Type-Options: nosniff`; `Referrer-Policy: strict-origin-when-cross-origin`; `X-Frame-Options: DENY`; restrictive `Content-Security-Policy` (`default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'`). |
| **CORS Policy** | `/portfolio/ask-itu/api/*` allows exact origin `https://dalibenj.com` only; `/portfolio/ask-itu/mcp` exposes MCP Streamable HTTP headers (`Mcp-Session-Id`) per protocol specification. |
| **Rate Limits & Quotas** | `/portfolio/ask-itu/mcp`: 30 requests/minute per IP (HTTP `429` with `Retry-After`); `/portfolio/ask-itu/api/chat/stream`: 10 turns/minute per IP; Global LLM cap: configurable daily ceiling (default `$5.00/day` equivalent token budget). |

## **5.7 View 7: Presentation & Institutional Identity View (`VW-07`, governed by `VP-07`)**

### **View Component `VC-07.1`: Synchronized Three-Pane UI & Responsive Layout Blueprint**

```
+-----------------------------------------------------------------------------+
| [Geometric Signal Icon] One-ITU Intelligence Gateway                        |
| [Badge: INDEPENDENT TECHNICAL POC • UNOFFICIAL]    [Connect MCP] [v1 Scope] |
+-----------------------------------------------------------------------------+
| Preloaded Hero Prompts: [5G Mid-Band Readiness (Hero)] [RR 5.430A] [SG13]   |
+-------------------------------+----------------------+----------------------+
| PANE 1: QUERY & CITED ANSWER  | PANE 2: LIVE MCP     | PANE 3: NORMATIVE    |
|                               | TOOL TRACE & JSON    | CONFLICT GRAPH       |
| - Streaming synthesis         | - Tool name + args   | - Interactive pan/   |
| - Clickable inline anchors    | - Latency (ms)       |   zoom directed graph|
| - Legal / non-authoritative   | - Cache status pill  | - Node status icons  |
|   notice                      | - Expandable copyable|   + color encoding   |
| - Prompt input box            |   Provenance JSON    | - Highlighted stale  |
|                               |                      |   normative edges    |
+-------------------------------+----------------------+----------------------+
| Footer: Unofficial independent PoC using public ITU & IETF data. Not        |
| affiliated with or endorsed by ITU. (ZERO links back to dalibenj.com)       |
+-----------------------------------------------------------------------------+
```

* **Responsive Behavior (`< 1024 px`):** Collapses Panes 1, 2, and 3 into a keyboard-accessible segmented tab bar (`Answer` \| `MCP Trace (n)` \| `Conflict Graph`) with live badge counters and zero horizontal scroll.  
* **Developer Self-Service Drawer (`Connect MCP`):** Displays copy-ready endpoint `https://dalibenj.com/portfolio/ask-itu/mcp`, full read-only tool catalog, and ready-to-paste JSON client snippets.

### **View Component `VC-07.2`: Institutional Design Token System (ITU-Harmonized, WCAG 2.1 AA)**

| Token Category | Token Values | Usage & Accessibility Rationale |
| :---- | :---- | :---- |
| **Primary Institutional Blues** | Cyan-Blue `#009EDB` (hover `#007EB0`), UN Blue `#4B92DB` | Active tabs, primary call-to-action buttons, focus rings, active link accents (paired with dark text or darkened `#0073A8` for white-on-blue text to guarantee `>= 4.5:1` contrast). |
| **Deep Navy / Slate Typography** | Deep Navy `#0F2942` (headings), Slate `#1E293B` (body), Muted Slate `#475569` (metadata) | High-contrast institutional readability exceeding WCAG 2.1 AA (`> 12:1` on white). |
| **Clean Document Surfaces** | Pure White `#FFFFFF` (cards/panes), Cool Light Gray `#F4F7FA` (canvas), Border `#D8E2EC` | Disciplined, document-centric UN/ITU portal look with restrained transitions. |
| **Conflict Graph Semantics** | Emerald `#0F766E` \+ checkmark (`In Force`), Amber `#B45309` \+ warning triangle (`Version Drift`), Crimson `#B91C1C` \+ alert octagon (`Superseded / Withdrawn`) | Dual-encoded (color \+ distinct geometric icon \+ text label) for full color-blind accessibility (`REQ-US-004`). |
| **Typography Pairing** | Sans-serif: `Inter` / `Source Sans 3` / system-ui; Monospace: `JetBrains Mono` / `ui-monospace` | Sans-serif for policy prose; monospace strictly for Recommendation IDs (`ITU-T Y.3100`), footnote anchors (`5.430A`), ISO-3 codes, and Provenance JSON. |

### **View Component `VC-07.3`: Non-Impersonation & Zero-Return Navigation Compliance Rules**

* **Strict Emblem Prohibition (`REQ-DC-008`):** Zero reproduction, tracing, or modification of the protected ITU logo, UN emblem, official ITU copyright notice, or `itu.int` top navigation chrome. Uses a wholly original geometric signal-node SVG mark.  
* **Persistent Visual Differentiation (`REQ-DC-009`, `REQ-US-002`):** Top bar displays an always-visible high-contrast badge (`INDEPENDENT TECHNICAL POC • UNOFFICIAL`); HTML `<title>`, OpenGraph metadata, favicon, and footer explicitly state non-affiliation with ITU and non-authoritative informational status.  
* **Zero-Return Boundary (`REQ-UI-001`, `REQ-DC-010`):** Zero anchor links, logo clicks, breadcrumbs, or footer links point back to `dalibenj.com` or any parent path outside `/portfolio/ask-itu`. Outbound links point exclusively to official public ITU/IETF source documents and API references.

# **6\. Architecture Correspondences and Consistency Rules (ISO/IEC/IEEE 42010:2022 §6.9)**

## **6.1 Cross-View Correspondence Rules (§6.9.1)**

To guarantee internal consistency across all seven views, the architecture enforces eight explicit Correspondence Rules:

| Rule ID | Linked Views / Elements | Formal Consistency Rule | Status |
| :---- | :---- | :---- | :---- |
| **CR-01** | `VW-02` Tools \<-\> `VW-06` Governance | Every MCP tool listed in `VC-02.3` shall route through `governance.py` (`VW-02`), carry `readOnlyHint: true`, enforce the 16 KB limit, emit the Provenance Envelope, and write an anonymized `audit_log` row (`VW-06`). | Verified |
| **CR-02** | `VW-02` Orchestrator \<-\> `VW-04` Sequence \<-\> `VW-05` Network | The `web-app` playground orchestrator (`VW-02`) shall invoke `mcp-server` exclusively via standard MCP Streamable HTTP over `one_itu_net` (`VW-05`), matching the live sequence in `VC-04.1`. | Verified |
| **CR-03** | `VW-02` Suites B/C \<-\> `VW-03` `corpus.db` | Every deterministic query in Suites B and C (`VC-02.3`) shall map exclusively to read-only tables/indexes in `corpus.db` or the startup-hydrated NetworkX graph (`VC-03.2`), with zero runtime mutations. | Verified |
| **CR-04** | `VW-01` Outbound APIs \<-\> `VW-06` SSRF Allowlist | The exact set of external data hosts in `VC-01.2` (`api.datahub.itu.int`, `datatracker.ietf.org`) shall match 1:1 with the hardcoded outbound domain allowlist in `VC-06.1`. | Verified |
| **CR-05** | `VW-05` Caddy Sub-Paths \<-\> `VW-07` SPA Base Path \<-\> `VW-06` CORS/Limits | Every public path in `VC-05.2` (`/portfolio/ask-itu/*`) shall align with Vite's `base`, FastAPI's `root_path`, CORS origin `https://dalibenj.com`, and per-IP rate limits in `VC-06.2`. | Verified |
| **CR-06** | `VW-04` Degradation States \<-\> `VW-03` `runtime.db` \<-\> `VW-07` UI Banners | Every fallback mode (`STALE_FALLBACK`, `CACHED_REPLAY`) in `VC-04.2` shall have a backing persistence table in `runtime.db` (`api_cache`, `demo_replays`) and a corresponding non-blocking UI status indicator (`VW-07`). | Verified |
| **CR-07** | `VW-04` Resource Budget \<-\> `VW-05` Docker Quotas | The sum of container memory limits in `VC-04.3` and `VW-05` (`512 MB + 384 MB + <=128 MB overhead`) shall not exceed the 1024 MB VPS hardware limit (`REQ-HW-001`). | Verified |
| **CR-08** | `VW-07` UI Chrome \<-\> `SRS` Non-Impersonation & Zero-Return | Zero `href` attributes in `VW-07` shall resolve to `dalibenj.com` root/parent paths, and zero SVG/image assets shall derive from official ITU/UN emblems (`REQ-DC-008`–`010`). | Verified |

## **6.2 SRS-to-Architecture Traceability Correspondence Matrix**

| SRS Requirement Group | Framed Concerns | Architecture Aspects | Realizing View Components | Governing ADRs |
| :---- | :---- | :---- | :---- | :---- |
| `REQ-UI-001` – `REQ-UI-006` | CON-06, CON-09 | ASP-03, ASP-05 | VC-07.1, VC-07.3, VC-04.1 | ADR-003, ADR-009 |
| `REQ-HW-001` – `REQ-HW-002` | CON-07 | ASP-04 | VC-04.3, VC-05.1, VC-05.3 | ADR-002 |
| `REQ-SW-001` – `REQ-SW-006` | CON-03, CON-04, CON-05 | ASP-06, ASP-01 | VC-01.2, VC-02.1, VC-02.2, VC-03.3 | ADR-001, ADR-002, ADR-008 |
| `REQ-CM-001` – `REQ-CM-005` | CON-06, CON-08 | ASP-03, ASP-02 | VC-05.1, VC-05.2, VC-06.2 | ADR-003 |
| `REQ-FN-001` – `REQ-FN-004` | CON-02, CON-04 | ASP-01, ASP-02 | VC-02.1, VC-02.3, VC-03.2, VC-06.1 | ADR-005 |
| `REQ-FN-101` – `REQ-FN-106` | CON-01, CON-04 | ASP-01, ASP-04 | VC-02.3, VC-03.2, VC-04.2 | ADR-001, ADR-007 |
| `REQ-FN-201` – `REQ-FN-205` | CON-01, CON-02, CON-05 | ASP-01 | VC-02.3, VC-03.2, VC-03.3, VC-04.2 | ADR-002, ADR-006 |
| `REQ-FN-301` – `REQ-FN-305` | CON-01, CON-05 | ASP-01 | VC-02.3, VC-03.1, VC-03.2, VC-03.3 | ADR-002, ADR-006 |
| `REQ-FN-401` – `REQ-FN-404` | CON-02, CON-03, CON-09 | ASP-01, ASP-04, ASP-06 | VC-02.1, VC-04.1, VC-04.2 | ADR-004, ADR-007, ADR-008 |
| `REQ-US-001` – `REQ-US-004` | CON-09, CON-10 | ASP-05 | VC-07.1, VC-07.2, VC-07.3 | ADR-009 |
| `REQ-PF-001` – `REQ-PF-005` | CON-07 | ASP-04 | VC-04.2, VC-04.3, VC-05.2 | ADR-002, ADR-007 |
| `REQ-DB-001` – `REQ-DB-003` | CON-05 | ASP-02 | VC-03.1, VC-03.2, VC-03.3 | ADR-002 |
| `REQ-DC-001` – `REQ-DC-005` | CON-06, CON-07, CON-11 | ASP-02, ASP-03 | VC-02.2, VC-05.1, VC-05.3 | ADR-003, ADR-010 |
| `REQ-DC-006` – `REQ-DC-010` | CON-06, CON-10 | ASP-03, ASP-05 | VC-07.2, VC-07.3 | ADR-009 |
| `REQ-SC-001` – `REQ-SC-004` | CON-02, CON-03, CON-08 | ASP-01, ASP-06 | VC-02.3, VC-06.2 | ADR-005, ADR-010 |
| `REQ-QA-001` – `REQ-QA-009` | CON-04, CON-08, CON-11 | ASP-02, ASP-04, ASP-06 | VC-04.2, VC-05.3, VC-06.1, VC-06.2 | ADR-007, ADR-008, ADR-010 |

**Consistency Check Summary:** All 11 Stakeholder Concerns, 6 Architecture Aspects, and all 16 SRS requirement groups map cleanly to concrete View Components and ADRs with zero orphan requirements and zero unresolved inter-view contradictions.

# **7\. Architecture Decisions and Rationale (ISO/IEC/IEEE 42010:2022 §6.10)**

## **ADR-001: Unified Multi-Suite MCP Gateway vs. Three Standalone Applications**

* **Status:** Accepted \| **Traced Concerns:** CON-01, CON-03, CON-11  
* **Context:** Combining Live Data Bridge, Radio Regulations Clause Translator, and Cross-Standard Conflict Mapper could be implemented as three separate web apps or one unified MCP server exposing modular tool suites.  
* **Alternatives Considered:** (A) Three separate microservices/UIs; (B) Single monolithic REST backend without MCP; (C) One FastMCP server exposing three modular Python suites (`live_data`, `radio_regs`, `conflict_mapper`) behind shared governance middleware.  
* **Decision:** Select **Option C**.  
* **Rationale & Consequences:** Directly embodies ITU's "One-ITU" mandate, eliminates duplicated governance/logging code, enables single-prompt cross-sectoral orchestration (Hero Queries), and fits cleanly within the 1024 MB VPS RAM budget. Trade-off: requires strict module boundaries and unit test isolation inside `mcp-server` so Suite A faults never affect Suites B/C.

## **ADR-002: Dual SQLite (`corpus.db` RO \+ `runtime.db` WAL) \+ In-Memory NetworkX vs. Neo4j / Vector DB**

* **Status:** Accepted \| **Traced Concerns:** CON-05, CON-07  
* **Context:** The system needs fast full-text clause lookup, directed citation graph traversal, and TTL API caching inside a 1024 MB RAM / 2 GB disk VPS envelope with zero external managed database dependencies (`REQ-DC-002`).  
* **Alternatives Considered:** (A) Neo4j \+ Qdrant \+ Redis containers; (B) PostgreSQL with pgvector; (C) Two physically separated SQLite 3 files (`corpus.db` mounted read-only with FTS5, `runtime.db` in WAL mode) plus an in-memory `NetworkX.DiGraph` loaded at startup.  
* **Decision:** Select **Option C**.  
* **Rationale & Consequences:** Neo4j alone consumes 512–1024 MB JVM heap, breaking the VPS memory budget. Dual SQLite \+ NetworkX uses under 30 MB RAM, guarantees `< 150 ms` p95 local queries, enforces physical read-only immutability on treaty data (`REQ-DB-001`), and keeps deployment single-command reproducible. Trade-off: scaling beyond \~50,000 Recommendations in a future v2 would warrant migrating the graph store, mitigated by isolating data access behind repository interfaces in Suites B and C.

## **ADR-003: Sub-Path Hosting (`/portfolio/ask-itu`) Behind Existing Caddy Proxy vs. Dedicated Subdomain**

* **Status:** Accepted \| **Traced Concerns:** CON-06, CON-08  
* **Context:** The owner operates `dalibenj.com` on a Debian VPS via Caddy and requires the application to live at `https://dalibenj.com/portfolio/ask-itu` without altering existing root-domain apps or exposing internal ports.  
* **Alternatives Considered:** (A) Dedicated subdomain (`itu.dalibenj.com`); (B) Sub-path mounting via Caddy `handle_path /portfolio/ask-itu*` with base-path-aware SPA (`base: '/portfolio/ask-itu/'`) and FastAPI (`root_path='/portfolio/ask-itu'`).  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Requires zero DNS changes, reuses the existing `dalibenj.com` TLS certificate, and keeps the URL cleanly scoped under the owner's portfolio path. Trade-off: sub-path routing requires disciplined relative asset URLs, explicit `flush_interval -1` for streaming, and trailing-slash normalization (`REQ-CM-001`), all enforced via integration tests.

## **ADR-004: Playground Orchestrator Invoking MCP Over Standard Streamable HTTP vs. Direct Python Calls**

* **Status:** Accepted \| **Traced Concerns:** CON-03, CON-09  
* **Context:** Because `web-app` and `mcp-server` run on the same VPS, `web-app` could import Python tool functions directly instead of speaking MCP.  
* **Alternatives Considered:** (A) Direct in-process Python function imports; (B) Standard MCP Streamable HTTP client connecting over `one_itu_net` to `http://mcp-server:8001/mcp`.  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Dogfoods the exact public MCP interface (`REQ-FN-401`), guarantees the Live MCP Tool Trace pane reflects authentic JSON-RPC tool discovery, latency, and provenance payloads, and ensures zero behavioral drift between the web demo and external MCP clients. Trade-off: adds \~2–5 ms loopback HTTP overhead, negligible against the 150–200 ms latency target.

## **ADR-005: Mandatory Governance & Provenance Envelope \+ 16 KB Truncation Middleware**

* **Status:** Accepted \| **Traced Concerns:** CON-02, CON-04  
* **Context:** Enterprise AI copilots fail governance audits when tools return untraceable raw JSON blobs or silently overflow model context windows.  
* **Alternatives Considered:** (A) Per-tool ad-hoc formatting; (B) Centralized middleware wrapper in `governance.py` enforcing Pydantic input validation, a uniform `provenance` envelope, 16 KB serialization truncation, and anonymized audit logging.  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Guarantees 100% schema consistency across all 13 tools (`REQ-FN-001`–`004`) and directly demonstrates enterprise ISD governance patterns.

## **ADR-006: Deterministic Bounded Vertical Slice (`ingest.py` \+ Regex/FTS5) vs. Full-Archive Semantic Embeddings**

* **Status:** Accepted \| **Traced Concerns:** CON-02, CON-05  
* **Context:** Legal Radio Regulations footnotes (`5.430A`) and normative standard citations (`ITU-T Y.3100`) require exact identifier precision where dense vector embeddings frequently retrieve wrong editions or drop critical footnotes.  
* **Alternatives Considered:** (A) Ingest entire ITU archive into vector embeddings; (B) Curated v1 vertical slice (Article 5 3300–3800 MHz \+ 15–20 interlinked ITU-R/ITU-T PDFs) parsed offline via PyMuPDF \+ deterministic regexes into exact SQLite keys, FTS5, and directed edges, with explicit `NOT_FOUND` boundaries.  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Guarantees zero-hallucination precision on treaty citations, makes the build verifiable within a short delivery window, and proves extensibility through the reproducible `ingest.py` CLI (`REQ-FN-305`).

## **ADR-007: Layered Resilience (`STALE_FALLBACK` \+ Deterministic `CACHED_REPLAY`)**

* **Status:** Accepted \| **Traced Concerns:** CON-04, CON-09  
* **Context:** ITU DataHub v2 can return unhandled upstream errors, and an unauthenticated public demo faces LLM API outage or daily budget exhaustion risks during recruiter evaluation.  
* **Alternatives Considered:** (A) Fail fast with HTTP 502/503; (B) Retain expired `api_cache` entries for labeled `STALE_FALLBACK` and pre-capture verified Hero Query SSE traces in `demo_replays` for labeled `CACHED_REPLAY`.  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Protects reviewer time-to-first-insight (`REQ-US-001`, `REQ-FN-404`) while maintaining full honesty through explicit UI mode badges and provenance `cache_status` tags.

## **ADR-008: Provider-Agnostic LLM Adapter with Per-IP Rate Limits & Daily Global Spend Cap**

* **Status:** Accepted \| **Traced Concerns:** CON-08, CON-11  
* **Context:** The hosted playground must remain free for reviewers without exposing the owner to unbounded LLM API charges or vendor lock-in.  
* **Alternatives Considered:** (A) Hardcoded single-vendor SDK with no cap; (B) Require reviewers to supply their own API keys (violates `REQ-US-001`); (C) OpenAI-compatible async adapter configured via `.env`, guarded by 10 turns/min per-IP limits and a hard daily token/USD ceiling.  
* **Decision:** Select **Option C**.  
* **Rationale & Consequences:** Preserves zero-friction reviewer onboarding while strictly capping financial risk and allowing instant model swaps without code changes (`REQ-SW-004`, `REQ-QA-004`).

## **ADR-009: ITU-Harmonized Visual Tokens with Strict Anti-Impersonation & Zero-Return Containment**

* **Status:** Accepted \| **Traced Concerns:** CON-06, CON-10  
* **Context:** Reviewers should recognize institutional design fluency aligned with ITU portals without any risk of trademark misuse, impersonation, or navigation escaping back to the personal site.  
* **Alternatives Considered:** (A) Generic dark developer theme; (B) Direct visual clone of `itu.int`; (C) Original institutional design system adopting ITU-harmonized cyan/blue/navy tokens and WCAG 2.1 AA typography paired with an original geometric icon, a persistent `INDEPENDENT TECHNICAL POC • UNOFFICIAL` header badge, and zero links back to `dalibenj.com`.  
* **Decision:** Select **Option C**.  
* **Rationale & Consequences:** Satisfies `REQ-DC-006` through `REQ-DC-010` and `REQ-UI-001`, balancing executive polish with strict legal/ethical clarity.

## **ADR-010: Strict Read-Only MCP Annotations & Hardened Non-Root Docker Runtime**

* **Status:** Accepted \| **Traced Concerns:** CON-08, CON-11  
* **Context:** Deploying an AI gateway on a shared VPS requires defense-in-depth aligned with ISD cybersecurity expectations.  
* **Alternatives Considered:** (A) Standard root Python containers with broad outbound access; (B) Non-root containers (`uid 10001`), dropped Linux capabilities, read-only `corpus.db` mount, strict outbound domain allowlist, and MCP `readOnlyHint: true` tool annotations.  
* **Decision:** Select **Option B**.  
* **Rationale & Consequences:** Minimizes blast radius on the shared VPS and models responsible enterprise deployment standards (`REQ-DC-003`, `REQ-QA-006`, `REQ-QA-007`).

# **8\. ISO/IEC/IEEE 42010:2022 Conformance & References**

## **8.1 Clause 6 Conformance Verification Checklist**

| ISO/IEC/IEEE 42010:2022 Clause | Mandatory Requirement | Satisfied In |
| :---- | :---- | :---- |
| **§6.1** Identification & Overview | Identify EoI, environment, version, status, author, summary, and conformance | Document Control Table & Section 1 |
| **§6.2** Stakeholders | Identify all stakeholders with an interest in the EoI | Section 2.1 (`STK-01`–`STK-05`) |
| **§6.3** Stakeholder Perspectives | Group concerns into intentional stakeholder perspectives | Section 2.2 (`PER-01`–`PER-05`) |
| **§6.4** Concerns | Identify concerns and trace to stakeholders and requirements | Section 2.3 (`CON-01`–`CON-11`) |
| **§6.5** Architecture Aspects | Specify cross-cutting characteristics reflected across views | Section 3 (`ASP-01`–`ASP-06`) |
| **§6.6** Architecture Viewpoints | Specify conventions, model kinds, and framed concerns for each viewpoint | Section 4 (`VP-01`–`VP-07`) |
| **§6.7 & §6.8** Views & View Components | Construct views governed by viewpoints with concrete view components | Section 5 (`VW-01`–`VW-07`, `VC-01.1`–`VC-07.3`) |
| **§6.9** Correspondences & Consistency | Record explicit cross-view correspondences, rules, and consistency checks | Section 6 (`CR-01`–`CR-08` & Traceability Matrix) |
| **§6.10** Decisions & Rationale | Record key architectural decisions, alternatives considered, and rationale | Section 7 (`ADR-001`–`ADR-010`) |

## **8.2 Normative and Informative References**

* **ISO/IEC/IEEE 42010:2022**, *Software, systems and enterprise — Architecture description*.  
* **SRS-OITU-MCP-001 (Version 1.1)**, *Software Requirements Specification — One-ITU Intelligence Gateway (ISO/IEC/IEEE 29148:2018)*.  
* **Model Context Protocol (MCP) Specification**, Streamable HTTP & stdio Transports (`modelcontextprotocol.io`).  
* **ITU Radio Regulations (2024 Edition)**, **ITU DataHub Public API v2** ([api.datahub.itu.int/v2](https://api.datahub.itu.int/v2)), and **IETF Datatracker Public REST API v1** ([datatracker.ietf.org/api/v1](https://datatracker.ietf.org/api/v1/)).  
* **W3C WCAG 2.1 Level AA**, **OWASP API Security Top 10 (2023)**, **OWASP Top 10 for LLM Applications**, and **UN System Principles for the Ethical Use of AI**.

