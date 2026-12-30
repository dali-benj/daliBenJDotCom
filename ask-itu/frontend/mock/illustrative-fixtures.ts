/**
 * ILLUSTRATIVE fixture data for the development mock (dev server and tests only, never shipped).
 * Document, footnote and indicator identifiers are real so screens look like production; values,
 * titles of liaison statements, timings and counts are placeholders that the real backend replaces.
 * No Radio Regulations text is reproduced here: verbatim fields hold a marked placeholder.
 */

import type { AppConfig, GraphData, GraphEdge, GraphNode, JsonObject, Suite, ToolCatalog, ToolInfo } from "../src/api/types";

export const MOCK_PUBLIC_BASE_URL = "https://dalibenj.com/portfolio/ask-itu";

export function mockConfig(llmDown: boolean): AppConfig {
  return {
    app: {
      name: "One-ITU Intelligence Gateway",
      version: "1.0.0-mock",
      public_base_url: MOCK_PUBLIC_BASE_URL,
      public_mcp_url: `${MOCK_PUBLIC_BASE_URL}/mcp`,
    },
    llm: llmDown
      ? { available: false, model: null, reason: "DAILY_BUDGET_EXHAUSTED" }
      : { available: true, model: "mock-llm-1", reason: null },
    hero_prompts: [
      {
        id: "hero-5g-midband",
        title: "Where do Kenya and Morocco stand on 5G?",
        subtitle: "Their connectivity statistics, the rules for the 3.5 GHz band and the standards behind it",
        prompt:
          "Compare Kenya and Morocco on Internet use and 5G coverage, explain the Region 1 allocation and footnote 5.430A for 3400-3600 MHz, check whether 4800-4990 MHz is covered, and audit the IMT-2020 Recommendations for references to superseded editions.",
        suites: ["A", "B", "C"],
        is_hero: true,
        replay_available: true,
      },
      {
        id: "rr-5430a",
        title: "What does footnote 5.430A of the Radio Regulations require?",
        subtitle: "The conditions it sets for mobile networks in 3 400 to 3 600 MHz, and how the band differs by world region",
        prompt: "What does Radio Regulations footnote 5.430A require, and which Region 1 allocation carries it?",
        suites: ["B"],
        is_hero: false,
        replay_available: true,
      },
      {
        id: "sg13-liaisons",
        title: "What do ITU and the IETF write to each other about 5G?",
        subtitle: "Formal messages between ITU-T Study Group 13 and the IETF, and how standards define a network slice",
        prompt:
          "Which recent IETF liaison statements involve ITU-T Study Group 13, and how do the ingested Recommendations define a network slice?",
        suites: ["A", "C"],
        is_hero: false,
        replay_available: false,
      },
    ],
    corpus: {
      rr_edition: "Edition of 2024",
      rr_slice: { start_mhz: 3300, end_mhz: 3800 },
      rr_footnotes: 27,
      recommendations: 20,
      status_checked_utc: "2026-12-29T09:00:00Z",
      built_utc: "2026-12-29T11:30:00Z",
    },
    limits: { chat_turns_per_minute: 10, mcp_requests_per_minute: 30, max_prompt_chars: 2000, max_payload_bytes: 16384 },
    disclaimer:
      "Unofficial independent proof of concept using public ITU and IETF data. Not affiliated with or endorsed by the International Telecommunication Union. Outputs are informational, not legal or regulatory advice.",
  };
}

// --- Tool catalog (SAD VC-02.3) -----------------------------------------------------------

type Property = JsonObject;

const str = (description: string, extra: JsonObject = {}): Property => ({ type: "string", description, ...extra });
const int = (description: string, extra: JsonObject = {}): Property => ({ type: "integer", description, ...extra });
const num = (description: string, extra: JsonObject = {}): Property => ({ type: "number", description, ...extra });
const list = (items: Property, description: string, extra: JsonObject = {}): Property => ({
  type: "array",
  items,
  description,
  ...extra,
});

function tool(
  suite: Suite,
  name: string,
  title: string,
  description: string,
  properties: Record<string, Property>,
  required: string[],
): ToolInfo {
  return {
    name,
    title,
    description,
    suite,
    input_schema: { type: "object", properties, required, additionalProperties: false },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true },
  };
}

const DOC_ID = str("Document identifier, e.g. ITU-T Y.3100", { minLength: 3, maxLength: 40 });

export const mockToolCatalog: ToolCatalog = {
  server: { name: "one-itu-gateway", version: "1.0.0-mock" },
  protocol_version: "2025-11-25",
  tools: [
    tool("A", "search_ict_indicators", "Search ICT indicators", "Ranked ITU DataHub indicator codes, names, units and short descriptions for a free-text query.", {
      query: str("Words to look for in indicator names", { minLength: 1, maxLength: 80 }),
      topic: str("Optional topic filter", { maxLength: 60 }),
      limit: int("Maximum number of indicators", { minimum: 1, maximum: 20, default: 10 }),
    }, ["query"]),
    tool("A", "get_country_indicator_series", "Country indicator series", "Chronological (year, value, unit, note) observations of one indicator for one country.", {
      country: str("Country name or ISO 3166-1 alpha-3 code", { minLength: 2, maxLength: 60 }),
      indicator_code: str("Indicator code, e.g. IT_NET_USER", { minLength: 2, maxLength: 40 }),
      start_year: int("First year", { minimum: 1960, maximum: 2100 }),
      end_year: int("Last year", { minimum: 1960, maximum: 2100 }),
    }, ["country", "indicator_code"]),
    tool("A", "compare_countries_connectivity", "Compare countries", "Latest aligned observations per country with explicit year-mismatch and gap flags. No interpolation.", {
      countries: list(str("Country name or ISO-3 code"), "Two to six countries", { minItems: 2, maxItems: 6 }),
      indicator_codes: list(str("Indicator code"), "One to five indicator codes", { minItems: 1, maxItems: 5 }),
    }, ["countries", "indicator_codes"]),
    tool("A", "get_indicator_methodology", "Indicator methodology", "Official definition, unit, scope and methodology caveats of one indicator.", {
      indicator_code: str("Indicator code, e.g. MOB_COV_5G", { minLength: 2, maxLength: 40 }),
    }, ["indicator_code"]),
    tool("A", "search_itu_liaison_statements", "Search ITU liaison statements", "IETF Datatracker liaison statements to and from ITU groups, with deadlines, action flags and official URLs.", {
      query: str("Words to look for in titles", { maxLength: 80 }),
      study_group: str("ITU group, e.g. SG13 or ITU-R WP5D", { maxLength: 30 }),
      action_required: { type: "boolean", description: "Only statements that ask for action" },
      since_date: str("Earliest posted date, YYYY-MM-DD", { pattern: "^\\d{4}-\\d{2}-\\d{2}$" }),
    }, []),
    tool("B", "lookup_rr_article_allocation", "Article 5 allocation lookup", "Article 5 allocation rows that intersect a frequency range, with primary (UPPERCASE) and secondary services and footnote ids. v1 corpus: 3300 to 3800 MHz.", {
      freq_start_mhz: num("Lower edge in MHz", { exclusiveMinimum: 0 }),
      freq_end_mhz: num("Upper edge in MHz", { exclusiveMinimum: 0 }),
      region: str("ITU Region", { enum: ["1", "2", "3", "All"], default: "All" }),
    }, ["freq_start_mhz"]),
    tool("B", "resolve_rr_footnote", "Resolve RR footnotes", "Verbatim Edition of 2024 footnote text with the printed page label, listed countries and cross-references.", {
      footnote_ids: list(str("Footnote id, e.g. 5.430A", { pattern: "^5\\.\\d{1,3}[A-Z]{0,2}$" }), "One to fifteen footnote ids", { minItems: 1, maxItems: 15 }),
    }, ["footnote_ids"]),
    tool("B", "search_rr_clauses", "Search RR clauses", "Ranked full-text matches over the ingested Radio Regulations footnotes and allocation rows.", {
      query: str("Words to search for", { minLength: 1, maxLength: 80 }),
      country: str("Only footnotes that list this country", { maxLength: 60 }),
      limit: int("Maximum number of matches", { minimum: 1, maximum: 15, default: 10 }),
    }, ["query"]),
    tool("B", "explain_clause_with_anchors", "Explain a clause with anchors", "Structured reading of one footnote (binding scope, affected services, geography, technical conditions), each part anchored to verbatim text.", {
      footnote_id: str("Footnote id, e.g. 5.430A", { pattern: "^5\\.\\d{1,3}[A-Z]{0,2}$" }),
    }, ["footnote_id"]),
    tool("C", "trace_normative_refs", "Trace normative references", "Outbound references of a document and the documents that cite it, with edition dates and publication status.", {
      doc_id: DOC_ID,
      depth: int("How many reference hops to follow", { minimum: 1, maximum: 3, default: 1 }),
    }, ["doc_id"]),
    tool("C", "detect_standard_conflicts", "Detect standard conflicts", "Conflicts among references of the given documents: SUPERSEDED_REFERENCE, VERSION_DRIFT or UNRESOLVED_REFERENCE, each with a verbatim excerpt.", {
      doc_ids: list(DOC_ID, "One to ten document ids", { minItems: 1, maxItems: 10 }),
    }, ["doc_ids"]),
    tool("C", "compare_term_definitions", "Compare term definitions", "Verbatim definitions of a term across the ingested Recommendations with clause anchors and divergence notes.", {
      term: str("Term to look up, e.g. network slice", { minLength: 2, maxLength: 80 }),
    }, ["term"]),
    tool("C", "get_conflict_subgraph", "Conflict subgraph", "Graph JSON (nodes with status and sector, edges with reference type and conflict severity) around the given documents.", {
      doc_ids: list(DOC_ID, "Seed document ids", { minItems: 1, maxItems: 10 }),
      depth: int("Reference hops from the seeds", { minimum: 1, maximum: 2, default: 1 }),
    }, ["doc_ids"]),
  ],
};

// --- Conflict graph (real document ids and reference lines, illustrative completeness) -------------

function recNode(
  id: string,
  title: string,
  edition: string | null,
  options: Partial<Pick<GraphNode, "status" | "ingested" | "is_seed" | "kind" | "conflict_count">> = {},
): GraphNode {
  const [sector, number = id] = id.replace("ITU-R Report ", "ITU-R ").split(" ") as [GraphNode["sector"], string?];
  const report = id.startsWith("ITU-R Report ");
  return {
    id,
    label: report ? `Rep. ${number}` : number,
    sector,
    kind: options.kind ?? (report ? "report" : "recommendation"),
    title,
    status: options.status ?? "In Force",
    edition,
    ingested: options.ingested ?? true,
    is_seed: options.is_seed ?? false,
    source_url: report
      ? `https://www.itu.int/pub/R-REP-${number}`
      : `https://www.itu.int/rec/${sector === "ITU-T" ? "T" : "R"}-REC-${number}`,
    conflict_count: options.conflict_count ?? 0,
  };
}

const NODES: GraphNode[] = [
  recNode("ITU-T Y.3100", "Terms and definitions for IMT-2020 network", "Y.3100 (09/17)", { is_seed: true, conflict_count: 2 }),
  recNode("ITU-T Y.3102", "Framework of the IMT-2020 network", "Y.3102 (05/18)", { is_seed: true, conflict_count: 1 }),
  recNode("ITU-R M.2012", "Detailed specifications of the terrestrial radio interfaces of IMT-Advanced", "M.2012-7 (02/2026)", { is_seed: true, conflict_count: 1 }),
  recNode("ITU-R M.2101", "Modelling and simulation of IMT networks and systems for use in sharing and compatibility studies", "M.2101-0 (02/2017)", { is_seed: true, conflict_count: 2 }),
  recNode("ITU-T Y.3101", "Requirements of the IMT-2020 network", "Y.3101 (01/18)", { conflict_count: 1 }),
  recNode("ITU-T Y.3112", "Framework for the support of network slicing in the IMT-2020 network", "Y.3112 (12/18)", { conflict_count: 1 }),
  recNode("ITU-T Y.3150", "High-level technical characteristics of network softwarization for IMT-2020", "Y.3150 (09/20)", { conflict_count: 5 }),
  recNode("ITU-T Y.3151", "High-level technical characteristics of network softwarization for IMT-2020: part SDN", "Y.3151 (04/19)", { conflict_count: 2 }),
  recNode("ITU-T Y.3152", "Advanced data plane programmability for IMT-2020", "Y.3152 (04/19)", { conflict_count: 2 }),
  recNode("ITU-R M.2150", "Detailed specifications of the terrestrial radio interfaces of IMT-2020", "M.2150-3 (02/2026)", { conflict_count: 1 }),
  recNode("ITU-T Y.2012", "Functional requirements and architecture of next generation networks", "Y.2012 (04/10)", { ingested: false, conflict_count: 1 }),
  recNode("ITU-T Y.3011", "Framework of network virtualization for future networks", "Y.3011 (01/12)", { ingested: false }),
  recNode("ITU-T G.7702", "Architecture for SDN control of transport networks", "G.7702 (04/22)", { ingested: false, conflict_count: 1 }),
  recNode("ITU-R Report M.2039", "Characteristics of terrestrial IMT systems for frequency sharing and interference analyses", "M.2039-4 (12/2025)", { ingested: false, conflict_count: 1 }),
  {
    id: "3GPP TR 36.942",
    label: "TR 36.942",
    sector: "External",
    kind: "external",
    title: "Radio Frequency (RF) system scenarios (3GPP technical report)",
    status: "External",
    edition: null,
    ingested: false,
    is_seed: false,
    source_url: null,
    conflict_count: 1,
  },
  {
    id: "ITU-T Y.3100-series Sup.44",
    label: "Y.Sup44",
    sector: "ITU-T",
    kind: "recommendation",
    title: "Supplement cited without a publication record in the corpus (illustrative unknown-status node)",
    status: "Unknown",
    edition: null,
    ingested: false,
    is_seed: false,
    source_url: null,
    conflict_count: 0,
  },
];

function edge(
  id: number,
  source: string,
  target: string,
  ref_type: GraphEdge["ref_type"],
  cited: [edition: string | null, status: GraphEdge["cited_edition_status"]],
  conflict: [kind: GraphEdge["conflict"], severity: GraphEdge["severity"]],
  where: [section: string, page: string],
  excerpt: string,
): GraphEdge {
  return {
    id: `e${id}`,
    source,
    target,
    ref_type,
    cited_edition: cited[0],
    cited_edition_status: cited[1],
    conflict: conflict[0],
    severity: conflict[1],
    source_section: where[0],
    source_page: where[1],
    excerpt,
    anchor: cited[0] ? `${source} -> ${target} (${cited[0]})` : `${source} -> ${target}`,
  };
}

const SOFTWARIZATION = "Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network softwarization for IMT-2020.";

const EDGES: GraphEdge[] = [
  edge(101, "ITU-T Y.3100", "ITU-T Y.2012", "Normative", ["2006", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], "[ITU-T Y.2012] Recommendation ITU-T Y.2012 (2006), Functional requirements and architecture of the NGN release 1."),
  edge(102, "ITU-T Y.3102", "ITU-T Y.3150", "Normative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], `[ITU-T Y.3150] ${SOFTWARIZATION}`),
  edge(103, "ITU-T Y.3112", "ITU-T Y.3150", "Normative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], "[ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High level technical characteristics of network softwarization for IMT-2020."),
  edge(104, "ITU-T Y.3151", "ITU-T Y.3150", "Normative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], `[ITU-T Y.3150] ${SOFTWARIZATION}`),
  edge(105, "ITU-T Y.3152", "ITU-T Y.3150", "Normative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], `[ITU-T Y.3150] ${SOFTWARIZATION}`),
  edge(106, "ITU-T Y.3151", "ITU-T G.7702", "Normative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["clause 2", "7"], "[ITU-T G.7702] Recommendation ITU-T G.7702 (2018), Architecture for SDN control of transport networks."),
  edge(107, "ITU-R M.2012", "ITU-R M.2150", "Normative", ["M.2150-2", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["Annex 1", "9"], "NR is not part of this Recommendation, and its description is contained in Recommendation ITU-R M.2150-2, Annex 1, \u00A7 1.1."),
  edge(108, "ITU-R M.2012", "ITU-R M.2150", "Normative", ["M.2150-3", "In Force"], [null, "none"], ["Annex 1", "25"], "For information, additional specifications are contained in Recommendation ITU-R M.2150-3, Annex 1, section 1.2."),
  edge(109, "ITU-R M.2101", "ITU-R Report M.2039", "Normative", ["M.2039-3", "Superseded"], ["SUPERSEDED_REFERENCE", "critical"], ["Annex 1", "17"], "See Report ITU-R M.2039-3, note (27) to Table 2, or 3GPP TR 36.942."),
  edge(110, "ITU-T Y.3152", "ITU-T Y.3100", "Informative", ["2018", "Unmatched"], ["VERSION_DRIFT", "warning"], ["Bibliography", "20"], "[b-ITU-T Y.3100] Recommendation ITU-T Y.3100 (2018), Terms and definitions IMT-2020 network."),
  edge(111, "ITU-R M.2101", "3GPP TR 36.942", "Informative", [null, null], ["UNRESOLVED_REFERENCE", "info"], ["Annex 1", "17"], "See Report ITU-R M.2039-3, note (27) to Table 2, or 3GPP TR 36.942."),
  edge(112, "ITU-T Y.3101", "ITU-T Y.3150", "Informative", ["2018", "Superseded"], ["SUPERSEDED_REFERENCE", "warning"], ["Bibliography", "22"], `[b-ITU-T Y.3150] ${SOFTWARIZATION}`),
  edge(113, "ITU-T Y.3102", "ITU-T Y.3100", "Normative", ["2017", "In Force"], [null, "none"], ["clause 2", "7"], "[ITU-T Y.3100] Recommendation ITU-T Y.3100 (2017), Terms and definitions for IMT-2020 network."),
  edge(114, "ITU-T Y.3101", "ITU-T Y.3100", "Informative", ["2017", "In Force"], [null, "none"], ["Bibliography", "22"], "[b-ITU-T Y.3100] Recommendation ITU-T Y.3100 (2017), Terms and definitions for IMT-2020 network."),
  edge(115, "ITU-T Y.3100", "ITU-T Y.3011", "Normative", ["2012", "In Force"], [null, "none"], ["clause 2", "7"], "[ITU-T Y.3011] Recommendation ITU-T Y.3011 (2012), Framework of network virtualization for future networks."),
  edge(116, "ITU-T Y.3112", "ITU-T Y.3100", "Normative", ["2017", "In Force"], [null, "none"], ["clause 2", "7"], "[ITU-T Y.3100] Recommendation ITU-T Y.3100 (2017), Terms and definitions for IMT-2020 network."),
  edge(117, "ITU-T Y.3102", "ITU-T Y.3100-series Sup.44", "Informative", [null, "Unmatched"], ["UNRESOLVED_REFERENCE", "info"], ["Bibliography", "23"], "[Illustrative mock excerpt for an unresolved bibliography entry.]"),
];

function summarise(nodes: readonly GraphNode[], edges: readonly GraphEdge[], omitted: [nodes: number, edges: number]): GraphData["summary"] {
  const count = (kind: GraphEdge["conflict"]): number => edges.filter((candidate) => candidate.conflict === kind).length;
  return {
    nodes: nodes.length,
    edges: edges.length,
    superseded_references: count("SUPERSEDED_REFERENCE"),
    version_drifts: count("VERSION_DRIFT"),
    unresolved_references: count("UNRESOLVED_REFERENCE"),
    omitted_nodes: omitted[0],
    omitted_edges: omitted[1],
  };
}

/** Subgraph around the seeds: edges that touch a seed, plus edges among the nodes those edges bring in. */
export function mockGraph(seedIds: readonly string[], omitted: [nodes: number, edges: number] = [0, 0]): GraphData {
  const known = seedIds.filter((id) => NODES.some((node) => node.id === id));
  const seeds = new Set(known);
  const reached = new Set(known);
  for (const candidate of EDGES) {
    if (seeds.has(candidate.source) || seeds.has(candidate.target)) {
      reached.add(candidate.source);
      reached.add(candidate.target);
    }
  }
  const edges = EDGES.filter((candidate) => reached.has(candidate.source) && reached.has(candidate.target));
  const nodes = NODES.filter((node) => reached.has(node.id)).map((node) => ({ ...node, is_seed: seeds.has(node.id) }));
  return { nodes, edges, seed_doc_ids: known, depth: 1, summary: summarise(nodes, edges, omitted) };
}

export const DEFAULT_SEEDS: readonly string[] = ["ITU-T Y.3100", "ITU-T Y.3102"];
export const HERO_SEEDS: readonly string[] = ["ITU-T Y.3100", "ITU-T Y.3102", "ITU-R M.2012", "ITU-R M.2101"];
export const ALL_MOCK_EDGES: readonly GraphEdge[] = EDGES;
