"""Static facts about the 13 pinned MCP tools that the web app needs before it can ask the server.

The suite letter is part of the WEB API CONTRACT (`tool_start.suite`, `api/tools[].suite`); the MCP
protocol has no such field, so the mapping lives here, keyed by the pinned tool names.
"""

from __future__ import annotations

from typing import Literal

Suite = Literal["A", "B", "C"]

TOOL_SUITES: dict[str, Suite] = {
    "search_ict_indicators": "A",
    "get_country_indicator_series": "A",
    "compare_countries_connectivity": "A",
    "get_indicator_methodology": "A",
    "search_itu_liaison_statements": "A",
    "lookup_rr_article_allocation": "B",
    "resolve_rr_footnote": "B",
    "search_rr_clauses": "B",
    "explain_clause_with_anchors": "B",
    "trace_normative_refs": "C",
    "detect_standard_conflicts": "C",
    "compare_term_definitions": "C",
    "get_conflict_subgraph": "C",
}

GRAPH_TOOL = "get_conflict_subgraph"
# Tools whose use means "standards were discussed": the graph pane must then show them (SAD VC-04.1 step 5).
GRAPH_TRIGGER_TOOLS = frozenset({"trace_normative_refs", "detect_standard_conflicts"})

# Request `_meta` key that carries the per-browser session id to the MCP server's audit log.
# Must equal mcp_server.governance.SESSION_META_KEY (asserted by tests/test_web_mcp_gateway.py); it is
# repeated here so that the web app imports nothing from the server package (SAD ADR-004, CR-02).
SESSION_META_KEY = "com.dalibenj/session"


def suite_of(tool_name: str) -> Suite | None:
    return TOOL_SUITES.get(tool_name)
