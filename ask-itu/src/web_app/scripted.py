"""Scripted synthesis: a preloaded prompt answered without a language model (REQ-FN-404, SAD ADR-007).

The plan of a hero prompt is executed for real over MCP. The answer is then composed from the tool
results by the template functions below, one per tool: each turns an envelope into a few Markdown
lines that quote values and wording from the envelope and cite its anchors. Nothing is inferred.
The composed answer goes through the same citation validator as a model's answer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .citations import CitationReport, enforce
from .hero_prompts import HeroPrompt
from .tool_session import ToolRecord, ToolRequest, ToolSession

CLOSING = (
    "_Composed from the tool results of this turn by fixed templates, without a language model. "
    "Unofficial reading: only the official ITU and IETF publications are authoritative._"
)
_MAX_WARNINGS_SHOWN = 3
_EXCERPT_CHARS = 430

Template = Callable[[ToolRecord], list[str]]


# --------------------------------------------------------------------------------------
# Small formatting helpers
# --------------------------------------------------------------------------------------


def _number(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return str(value)
    return f"{value:,.2f}".rstrip("0").rstrip(".").replace(",", " ")


def _unit(unit: str | None) -> str:
    if not unit:
        return ""
    return "%" if unit.lower().startswith("percentage") else unit[0].lower() + unit[1:]


def _excerpt(text: str, limit: int = _EXCERPT_CHARS) -> str:
    """The start of a verbatim text, cut at a sentence end and marked when shortened."""
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[: cut + 1 if cut > 0 else limit].rstrip() + " […]"


def _no_data(record: ToolRecord) -> list[str]:
    """What to say when a tool returned an error or nothing: its own message, and no more."""
    error = record.envelope.get("error")
    if error:
        return [f"- `{record.tool}` returned no data: {error.get('message', 'the call failed')}"]
    message = record.data.get("message") or "The gateway holds no verified data for this request."
    return [f"- {message}"]


def _result_anchor(record: ToolRecord) -> str:
    """A citation for a statement about the result as a whole (a count of its rows): its first record anchor."""
    anchors = [a for a in (record.envelope.get("provenance") or {}).get("exact_anchors") or [] if isinstance(a, str) and a.strip()]
    records = [anchor for anchor in anchors if not anchor.startswith("https://")]
    chosen = (records or anchors)[:1]
    return f" [[{chosen[0]}]]" if chosen else ""


def _source_note(record: ToolRecord) -> str:
    provenance = record.envelope.get("provenance") or {}
    fetched = provenance.get("edition_or_fetched_utc")
    names = {
        "ITU_DATAHUB_V2": "the ITU DataHub API",
        "WB_DATA360_ITU_DH": "the ITU DataHub dataset as republished by the World Bank Data360 API (a mirror, not the ITU API itself)",
        "IETF_DATATRACKER_V1": "the IETF Datatracker API",
    }
    states = {"CACHE_HIT": "served from the gateway cache", "STALE_FALLBACK": "an expired cached copy"}
    state = states.get(provenance.get("cache_status"), "retrieved live")
    return f"_Source: {names.get(provenance.get('source_system'), 'the gateway')}, {state}, fetched {fetched}._"


# --------------------------------------------------------------------------------------
# Suite A templates
# --------------------------------------------------------------------------------------


def _is_percent(unit: str | None) -> bool:
    return bool(unit) and unit.lower().startswith("percentage")


def _observation(row: dict[str, Any] | None) -> str:
    """One table cell. The unit is written in the cell for percentages and in the row label otherwise."""
    if row is None or row.get("missing") or row.get("value") is None:
        return "no observation"
    percent = " %" if _is_percent(row.get("unit")) else ""
    return f"{_number(row['value'])}{percent} ({row['year']}) [[{row['anchor']}]]"


def _comparison_row(comparison: dict[str, Any], names: dict[str, str]) -> str:
    indicator = comparison["indicator"]
    label = indicator["name"].removesuffix(" (ITU)")
    if not _is_percent(indicator.get("unit")) and indicator.get("unit"):
        label += f" ({indicator['unit']})"
    rows = {row["iso3"]: row for row in comparison["rows"]}
    cells = " | ".join(_observation(rows.get(iso3)) for iso3 in names)
    return f"| {label} [[{indicator['code']}]] | {cells} |"


def _common_year_note(comparison: dict[str, Any], names: dict[str, str]) -> str:
    indicator = comparison["indicator"]
    common = "; ".join(
        f"{names[value['iso3']]} {_number(value['value'])} {_unit(indicator.get('unit'))} [[{value['anchor']}]]"
        for value in comparison["latest_common_values"]
    )
    return (
        f"- {indicator['name'].removesuffix(' (ITU)')}: the latest observations are not from the same year. "
        f"In {comparison['latest_common_year']}, the latest year all countries report: {common}."
    )


def render_comparison(record: ToolRecord) -> list[str]:
    countries = record.data.get("countries") or []
    comparisons = record.data.get("comparisons") or []
    if not countries or not comparisons:
        return _no_data(record)
    names = {country["iso3"]: country["name"] for country in countries}
    table = ["| Indicator | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
    notes: list[str] = []
    for comparison in comparisons:
        if not comparison.get("found"):
            notes.append(f"- `{comparison['indicator']['code']}`: {comparison.get('message', 'no data')}")
            continue
        table.append(_comparison_row(comparison, names))
        if comparison.get("year_mismatch") and comparison.get("latest_common_year"):
            notes.append(_common_year_note(comparison, names))
    return [*table, "", *notes, *([""] if notes else []), _source_note(record)]


def render_series(record: ToolRecord) -> list[str]:
    series = record.data.get("series") or []
    if not series:
        return _no_data(record)
    indicator, country = record.data["indicator"], record.data["country"]
    lines = [f"**{indicator['name']}, {country['name']}** [[{indicator['code']}]]", ""]
    lines += [f"- {point['year']}: {_number(point['value'])} {_unit(point.get('unit'))} [[{point['anchor']}]]" for point in series[-8:]]
    return [*lines, "", _source_note(record)]


def render_indicator_search(record: ToolRecord) -> list[str]:
    indicators = record.data.get("indicators") or []
    if not indicators:
        return _no_data(record)
    total = record.envelope.get("total_available") or len(indicators)
    lines = [f"{total} indicators match; the first {len(indicators)}{_result_anchor(record)}:", ""]
    for item in indicators:
        years = item.get("years_available") or {}
        span = f", {years.get('start')} to {years.get('end')}" if years else ""
        lines.append(f"- `{item['indicator_code']}`: {item['name']} ({item.get('unit')}{span}) [[{item['anchor']}]]")
    return [*lines, "", _source_note(record)]


def render_methodology(record: ToolRecord) -> list[str]:
    data = record.data
    if not data.get("definition") and not data.get("methodology"):
        return _no_data(record)
    lines = [f"**{data.get('name')}** (`{data.get('code')}`, {data.get('unit')}) [[{data['anchor']}]]", ""]
    if data.get("definition"):
        lines.append(f"- Definition: {data['definition']} [[{data['anchor']}]]")
    if data.get("methodology"):
        lines.append(f"- Collection: {data['methodology']} [[{data['anchor']}]]")
    lines += [f"- Caveat: {caveat} [[{data['anchor']}]]" for caveat in data.get("caveats") or []]
    return [*lines, "", _source_note(record)]


def render_liaisons(record: ToolRecord) -> list[str]:
    statements = record.data.get("statements") or []
    if not statements:
        return _no_data(record)
    total = record.envelope.get("total_available") or len(statements)
    shown = "" if total == len(statements) else f"; the {len(statements)} newest are listed"
    lines = [f"{total} statement{'s' if total != 1 else ''} match{'' if total != 1 else 'es'}{shown}{_result_anchor(record)}.", ""]
    for item in statements:
        deadline = f", deadline {item['deadline']}" if item.get("deadline") else ""
        tags = f", tagged {', '.join(item['tags'])}" if item.get("tags") else ""
        lines.append(
            f"- **{item['posted_date']}**: {item['title'].strip()} "
            f"(from {', '.join(item['from'])} to {', '.join(item['to'])}; {item['purpose']}{deadline}{tags}) "
            f"[[{item['anchor']}]]"
        )
    return [*lines, "", _source_note(record)]


# --------------------------------------------------------------------------------------
# Suite B templates
# --------------------------------------------------------------------------------------


def _services(services: list[dict[str, Any]], category: str) -> str:
    named = [
        service["name"] + (f" (fn. {', '.join(service['footnotes'])})" if service.get("footnotes") else "")
        for service in services
        if service.get("category") == category
    ]
    return ", ".join(named) if named else "none"


def render_allocation(record: ToolRecord) -> list[str]:
    rows = record.data.get("allocations") or []
    if not rows:
        return _no_data(record)
    lines = []
    for row in sorted(rows, key=lambda row: (row["region"], row["freq_start_mhz"])):
        band_footnotes = f" Band footnotes: {', '.join(row['band_footnotes'])}." if row.get("band_footnotes") else ""
        lines.append(
            f"- **{row['band_label']} MHz, Region {row['region']}** (printed page {row['source_page']}) "
            f"[[{row['anchor']}]]: primary {_services(row['services'], 'primary')}; "
            f"secondary {_services(row['services'], 'secondary')}.{band_footnotes}"
        )
    return [*lines, "", "_Service names are quoted as printed: CAPITALS mark a primary service, normal characters a secondary one._"]


def render_footnotes(record: ToolRecord) -> list[str]:
    footnotes = record.data.get("footnotes") or []
    if not footnotes:
        return _no_data(record)
    lines = []
    for footnote in footnotes:
        if not footnote.get("found"):
            lines.append(f"- **No. {footnote['footnote_id']}**: {footnote.get('message', 'not in the v1 corpus')}")
            continue
        tag = f"{footnote['wrc_tag']}, " if footnote.get("wrc_tag") else ""
        rows = ", ".join(f"[[{row['anchor']}]]" for row in footnote.get("appears_in") or [])
        attached = f" Attached to {rows}." if rows else ""
        lines.append(
            f"- **No. {footnote['footnote_id']}** ({tag}printed page {footnote['source_page']}) "
            f"[[{footnote['anchor']}]]: “{_excerpt(footnote['verbatim_text'])}”{attached}"
        )
    omitted = [str(footnote_id) for footnote_id in record.data.get("omitted_footnote_ids") or []]
    if omitted:  # the server kept the result under its payload limit and names what it left out
        lines.append(
            f"- Not returned in this call, to stay under the payload limit: No. {', '.join(omitted)}. "
            f"`{record.tool}` returns them when it is called again with these numbers{_result_anchor(record)}."
        )
    return lines


def render_clause_search(record: ToolRecord) -> list[str]:
    results = record.data.get("results") or []
    if not results:
        return _no_data(record)
    return [
        f"- **No. {item['footnote_id']}** (printed page {item['source_page']}) [[{item['anchor']}]]: “{item['snippet'].strip()}”"
        for item in results
    ]


def render_explanation(record: ToolRecord) -> list[str]:
    data = record.data
    if not data.get("found"):
        return _no_data(record)
    anchor = f"[[{data['anchor']}]]"
    lines = [
        f"**No. {data['footnote_id']}** ({data.get('wrc_tag') or 'no conference tag'}, printed page "
        f"{data['source_page']}, Edition of {data['edition']}) {anchor}",
        "",
        "Rule-based reading, each line derived from a verbatim excerpt of the footnote:",
        "",
    ]
    lines += [f"- {sentence['text']} {anchor}" for sentence in data.get("plain_language") or []]
    rows = (data.get("geographic_applicability") or {}).get("table_rows") or []
    for row in rows:
        target = f"the service {row['service']}" if row.get("service") else "the band"
        lines.append(f"- In the Table of Frequency Allocations it is attached to {target}, Region {row['region']}. [[{row['anchor']}]]")
    outside = [
        ("No. " if item.get("kind") == "provision" else "") + item["anchor"].removeprefix("RR ")
        for item in data.get("cited_anchors") or []
        if not item.get("in_corpus")
    ]
    if outside:
        lines.append(f"- It refers to {', '.join(outside)}; their text is outside the v1 corpus and is not reproduced. {anchor}")
    lines += ["", "Verbatim text:", "", f"> {data['verbatim_text']} {anchor}"]
    if data.get("not_legal_advice"):
        lines += ["", f"_{data['not_legal_advice']}_"]
    return lines


# --------------------------------------------------------------------------------------
# Suite C templates
# --------------------------------------------------------------------------------------


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _severity_label(severity: str | None) -> str:
    return {"critical": "Critical", "warning": "Warning"}.get(severity or "", "Note")


def _superseded_groups(conflicts: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(severity, line) per superseded edition: documents that cite the same edition share one line."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for conflict in conflicts:
        if conflict.get("category") == "SUPERSEDED_REFERENCE":
            key = (conflict["target"]["doc_id"], str(conflict["cited_edition"]), conflict["ref_type"])
            groups.setdefault(key, []).append(conflict)
    lines = []
    for (target, edition, ref_type), members in groups.items():
        first = members[0]
        citing = ", ".join(
            f"{member['source']['doc_id']} ({member.get('source_section')}, page {member.get('source_page')}) [[{member['anchor']}]]"
            for member in members
        )
        lines.append(
            (
                first["severity"],
                f"- **{_severity_label(first['severity'])}**: edition {edition} of {target} is "
                f"{str(first['cited_edition_status']).lower()}; the edition in force is "
                f"{first['target'].get('in_force_edition')}. Cited as {_article(ref_type)} {ref_type.lower()} reference by {citing}.",
            )
        )
    return lines


def _other_conflicts(conflicts: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (
            conflict.get("severity", "info"),
            f"- **{_severity_label(conflict.get('severity'))}, {str(conflict['category']).replace('_', ' ').lower()}**: "
            f"{conflict['explanation']} [[{conflict['anchor']}]]",
        )
        for conflict in conflicts
        if conflict.get("category") != "SUPERSEDED_REFERENCE"
    ]


def render_conflicts(record: ToolRecord) -> list[str]:
    data = record.data
    conflicts = data.get("conflicts")
    if conflicts is None:
        return _no_data(record)
    scope = data.get("scope") or {}
    seeds = scope.get("seed_doc_ids") or []
    audited = ", ".join(f"{doc_id} [[{doc_id}]]" for doc_id in seeds)
    lines = [
        f"Audited: {audited}, together with the documents they cite directly "
        f"({scope.get('documents')} documents, {scope.get('citations')} citations).",
        "",
    ]
    if not conflicts:
        return [*lines, f"- No conflict was found in this scope. {' '.join(f'[[{doc_id}]]' for doc_id in seeds)}"]
    findings = [*_superseded_groups(conflicts), *_other_conflicts(conflicts)]
    critical = [line for severity, line in findings if severity == "critical"]
    others = [line for severity, line in findings if severity != "critical"]
    lines += [*critical, *others[:_MAX_WARNINGS_SHOWN]]
    hidden = len(others) - _MAX_WARNINGS_SHOWN
    if hidden > 0:
        lines.append(
            f"- {hidden} further warning{'s are' if hidden != 1 else ' is'} listed in the tool result of "
            f"`{record.tool}`{_result_anchor(record)}."
        )
    return [*lines, "", *[f"_{notice}_" for notice in (record.envelope.get("notices") or [])[:1]]]


def render_trace(record: ToolRecord) -> list[str]:
    document = record.data.get("document")
    if not document:
        return _no_data(record)
    counts = record.data.get("counts") or {}
    outbound, inbound = counts.get("outbound") or {}, counts.get("inbound") or {}
    lines = [
        f"**{document['doc_id']}**, {document['title']} ({document['status']}, edition {document['edition']}) "
        f"[[{document['anchor']}]] cites {outbound.get('documents', 0)} documents "
        f"({outbound.get('normative', 0)} normative) and is cited by {inbound.get('documents', 0)}.",
        "",
    ]
    for item in [ref for ref in record.data.get("outbound") or [] if ref.get("ref_type") == "Normative"][:10]:
        edition = f", edition cited {item['cited_edition']}" if item.get("cited_edition") else ", undated"
        status = f" ({item['cited_edition_status']})" if item.get("cited_edition_status") else ""
        lines.append(f"- Normative reference to {item['doc_id']}{edition}{status} [[{item['anchor']}]]")
    return lines


def render_terms(record: ToolRecord) -> list[str]:
    variants = record.data.get("variants") or []
    if not variants:
        return _no_data(record)
    data = record.data
    lines = [
        f"**{data['term']}**: {data['distinct_texts']} distinct definition text(s) in {data['documents']} documents; "
        f"word-level divergence: {data['divergence']}{_result_anchor(record)}.",
        "",
    ]
    for variant in variants[:5]:
        sources = " ".join(f"[[{definition['anchor']}]]" for definition in variant["definitions"][:4])
        lines.append(f"- Variant {variant['variant']} ({variant['divergence']}, {variant['documents']} documents): “{variant['definition_text']}” {sources}")
    return lines


def render_subgraph(record: ToolRecord) -> list[str]:
    summary = record.data.get("summary") or {}
    if not summary.get("nodes"):
        return _no_data(record)
    line = (
        f"The graph pane shows {summary['nodes']} documents and {summary['edges']} citations around these "
        f"Recommendations, conflict citations first{_result_anchor(record)}."
    )
    if summary.get("omitted_nodes"):
        line += (
            f" {summary['omitted_nodes']} further documents and {summary['omitted_edges']} citations of the "
            f"neighbourhood are not drawn, to stay under the payload limit{_result_anchor(record)}."
        )
    return [line]


TEMPLATES: dict[str, Template] = {
    "search_ict_indicators": render_indicator_search,
    "get_country_indicator_series": render_series,
    "compare_countries_connectivity": render_comparison,
    "get_indicator_methodology": render_methodology,
    "search_itu_liaison_statements": render_liaisons,
    "lookup_rr_article_allocation": render_allocation,
    "resolve_rr_footnote": render_footnotes,
    "search_rr_clauses": render_clause_search,
    "explain_clause_with_anchors": render_explanation,
    "trace_normative_refs": render_trace,
    "detect_standard_conflicts": render_conflicts,
    "compare_term_definitions": render_terms,
    "get_conflict_subgraph": render_subgraph,
}


# --------------------------------------------------------------------------------------
# Composition and the scripted turn
# --------------------------------------------------------------------------------------


def render_record(record: ToolRecord) -> list[str]:
    if record.is_error or record.envelope.get("data") is None:
        return _no_data(record)
    return TEMPLATES[record.tool](record)


def compose_answer(hero: HeroPrompt, records_by_step: list[ToolRecord]) -> str:
    """Sections in the order the headings first appear in the plan; one template block per tool call."""
    steps = [step for round_steps in hero.plan for step in round_steps]
    sections: dict[str, list[str]] = {}
    for step, record in zip(steps, records_by_step, strict=True):
        block = sections.setdefault(step.heading, [])
        if block:
            block.append("")
        block.extend(render_record(record))
    lines: list[str] = []
    for heading, block in sections.items():
        lines += [f"### {heading}", "", *block, ""]
    return "\n".join([*lines, CLOSING])


async def run_scripted_plan(hero: HeroPrompt, tools: ToolSession) -> CitationReport:
    """Execute the plan over MCP, compose the answer and pass it through the citation validator."""
    records: list[ToolRecord] = []
    for round_steps in hero.plan:
        requests = [ToolRequest(step.tool, step.arguments) for step in round_steps]
        records.extend(await tools.call_many(requests, "script"))
    await tools.ensure_graph()
    return enforce(compose_answer(hero, records), tools.anchors)
