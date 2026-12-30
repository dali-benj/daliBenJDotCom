"""ITU-T Recommendation parser: clause 2, Bibliography and clause 3 (REQ-SW-005, REQ-FN-305).

All 13 ITU-T documents of the corpus share one template:
* clause 2 "References" lists the normative references, the Bibliography (last clause) the
  informative ones. An entry starts at a line beginning with "[key]"; its body is
  `Recommendation ITU-<T|R> <id>[-<rev>][/<alias>] (<YYYY>)[ Corrigendum <n> (<YYYY>)], <title>.`
* clause 3 "Definitions" has 3.1 "Terms defined elsewhere" (each with a source key) and
  3.2 "Terms defined in this Recommendation".
* Headings arrive as two lines ("2", "References") or as one ("3.1.10 network softwarization ...").

Errors in the published documents are tolerated and flagged, never corrected silently: a body
without "ITU-R", a key and a body that name different documents (identity comes from the key,
the edition from the body), dual numbers ("Y.4406/Y.2016"), malformed years ("(202016)"), and a
source key with its opening bracket missing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .rec_common import (
    DOT_LEADER_RE,
    INFORMATIVE,
    NORMATIVE,
    Citation,
    Definition,
    RecExtraction,
    norm_ws,
    page_lines,
)

PageLine = tuple[int, str]  # (1-based PDF page, line)

_FOOTER_RE = re.compile(r"^Rec\.\s+ITU-T\s+[A-Z]\.\d+(?:\.\d+)?(?:/[A-Z]\.\d+)?\s+\(\d{2}/\d{4}\)\s*$")
_BACK_COVER = "SERIES OF ITU-T RECOMMENDATIONS"
_IMPRINT_RE = re.compile(r"^(?:Printed in Switzerland|Geneva, \d{4})")
_TOC_PAGE_MIN_LEADERS = 3

_REC_ID = r"[A-Z]{1,3}\.\d+(?:\.\d+)*"
_ENTRY_RE = re.compile(r"^\[([^\]]{2,60})\]\s*(.*)$")
_KEY_REC_RE = re.compile(
    rf"^ITU-([TR])\s+(?:Rec\.\s+)?({_REC_ID})(?:-(\d+))?(?:/{_REC_ID})?(?:\s+(?:C\d+|Cor\.?\s*\d+|Amd\.?\s*\d+))?$"
)
_BODY_REC_RE = re.compile(
    rf"^(Recommendation|Report)\s+(?:ITU-([TR])\s+)?({_REC_ID})(?:-(\d+))?((?:/{_REC_ID})*)"
    r"(?:\s*\|\s*ISO/IEC\s+[\d\-: ]+)?\s*(?:\((?:\d{2}/)?(\d{4})\))?"
)
_COMPONENT_RE = re.compile(r"\s*(Corrigendum|Amendment|Cor\.|Amd\.)\s*(\d+)\s*(?:\(\d{4}\))?")
_COMPONENT_ABBR = {"Corrigendum": "Cor.", "Cor.": "Cor.", "Amendment": "Amd.", "Amd.": "Amd."}
_YEAR_RE = re.compile(r"\((?:\d{2}/)?((?:19|20)\d{2})(?:-\d{2})?\)")
_MALFORMED_YEAR_RE = re.compile(r"\(\d{5,}\)")
_TITLE_AFTER_YEAR_RE = re.compile(r"\)[,.]?\s+(.+)$")

_SUBCLAUSE_RE = re.compile(r"^3\.[12](?:\s+Terms? defined.*)?$")
_DEFINITION_NUMBER_RE = re.compile(r"^(3\.[12]\.\d+)(?:\s+(.*))?$")
# <term> [(<abbr>)] [[<source key>]] [(Based on ...)]: <text>. The second source alternative
# accepts a key whose opening bracket is missing ("mobile network b-ITU-T Q.1762]: ...").
_DEFINITION_RE = re.compile(
    r"^(?P<term>[^\[\]:]+?)\s*"
    r"(?:(?:\[(?P<source>[^\]]+)|(?P<unbracketed>b-ITU-[TR] [^\]]+))\])?\s*"
    r"(?P<based>\([Bb]ased on[^)]*\))?\s*:\s+(?P<text>.+)$"
)
_LEADING_BASED_ON_RE = re.compile(r"^\(([Bb]ased on[^)]*)\)\s*")
_NOTE_SPLIT_RE = re.compile(r"\s+(?=NOTE(?:\s+\d+)?\s+[\u2013-]\s)")
_TRAILING_ABBREVIATION_RE = re.compile(r"\s*\([^)]*\)\s*$")


def parse_itu_t(doc: Any) -> RecExtraction:
    """Extract citations and definitions from an open PyMuPDF document."""
    return extract_itu_t(body_lines(page_lines(page) for page in doc))


def body_lines(pages: Iterable[list[str]]) -> list[PageLine]:
    """Lines of the body pages. Table-of-contents pages, the back cover and running footers are
    dropped: a contents page repeats every heading, which would end clause 2 too early."""
    out: list[PageLine] = []
    for number, lines in enumerate(pages, start=1):
        if sum(1 for line in lines if DOT_LEADER_RE.search(line)) >= _TOC_PAGE_MIN_LEADERS:
            continue
        if any(line.startswith(_BACK_COVER) for line in lines):
            break
        out.extend((number, line) for line in lines if not _FOOTER_RE.match(line) and not _IMPRINT_RE.match(line))
    return out


def extract_itu_t(lines: list[PageLine]) -> RecExtraction:
    result = RecExtraction()
    references = find_heading(lines, "2", r"References")
    definitions = find_heading(lines, "3", r"(?:Terms and )?[Dd]efinitions?", references[1] if references else 0)
    abbreviations = find_heading(lines, "4", r"Abbreviations(?: and acronyms)?", definitions[1] if definitions else 0)
    bibliography = _last_bibliography_heading(lines)

    if references and definitions:
        entries = parse_reference_entries(lines[references[1] : definitions[0]], NORMATIVE, "clause 2")
        result.citations.extend(entries)
        if not entries and "None." not in {line for _page, line in lines[references[1] : definitions[0]]}:
            result.flags.append("clause 2: no reference entry found")
    else:
        result.flags.append("clause 2: heading '2 References' or '3 Definitions' not found")
    if definitions and abbreviations:
        found, flags = parse_definitions(lines[definitions[1] : abbreviations[0]])
        result.definitions.extend(found)
        result.flags.extend(flags)
    else:
        result.flags.append("clause 3: heading '3 Definitions' or '4 Abbreviations' not found")
    if bibliography is not None:
        result.citations.extend(parse_reference_entries(lines[bibliography + 1 :], INFORMATIVE, "Bibliography"))
    else:
        result.flags.append("Bibliography: heading not found")
    result.flags.extend(
        f"{c.section} [{_ENTRY_RE.match(c.excerpt).group(1)}]: {flag}" for c in result.citations for flag in c.flags
    )
    return result


def reference_key_to_doc_id(key: str) -> str:
    """"b-ITU-R M.2083-0" -> "ITU-R M.2083". A key that is not a Recommendation id loses only its "b-"."""
    bare = key.removeprefix("b-")
    m = _KEY_REC_RE.match(bare)
    return f"ITU-{m.group(1)} {m.group(2)}" if m else bare


def find_heading(lines: list[PageLine], number: str, title_pattern: str, start: int = 0) -> tuple[int, int] | None:
    """(index of the heading, index of the first line after it), for "2" + "References" on two
    lines or "2 References" on one."""
    title = re.compile(title_pattern + r"$", re.IGNORECASE)
    one_line = re.compile(re.escape(number) + r"\s+(.*)$")
    for i in range(start, len(lines)):
        line = lines[i][1]
        if line == number and i + 1 < len(lines) and title.match(lines[i + 1][1]):
            return i, i + 2
        m = one_line.match(line)
        if m and title.match(m.group(1)):
            return i, i + 1
    return None


def _last_bibliography_heading(lines: list[PageLine]) -> int | None:
    for i in range(len(lines) - 1, -1, -1):
        if lines[i][1] == "Bibliography":
            return i
    return None


# ---------------------------------------------------------------------------------------
# reference entries
# ---------------------------------------------------------------------------------------


def parse_reference_entries(lines: list[PageLine], ref_type: str, section: str) -> list[Citation]:
    """Entries of clause 2 or of the Bibliography. An entry runs from its "[key]" line to the next."""
    entries: list[tuple[int, list[str]]] = []
    for page, line in lines:
        if _ENTRY_RE.match(line):
            entries.append((page, [line]))
        elif entries:
            entries[-1][1].append(line)
    citations = []
    for page, parts in entries:
        excerpt = norm_ws(" ".join(parts))
        m = _ENTRY_RE.match(excerpt)
        key, body = m.group(1).strip(), norm_ws(m.group(2))
        citations.append(classify_reference(key, body, ref_type, section, page, excerpt))
    return citations


def classify_reference(key: str, body: str, ref_type: str, section: str, page: int, excerpt: str) -> Citation:
    """Identify the cited document and edition from the bracket key and the entry body."""
    key_match = _KEY_REC_RE.match(key.removeprefix("b-"))
    body_match = _BODY_REC_RE.match(body)
    common = {"ref_type": ref_type, "section": section, "page": page, "excerpt": excerpt}
    if body_match:
        return _itu_citation(key_match, body_match, body, common)
    year = _YEAR_RE.search(body)
    title = _TITLE_AFTER_YEAR_RE.search(body)
    flags = ["malformed year"] if not year and _MALFORMED_YEAR_RE.search(body) else []
    kind = "external"
    if key_match:  # the key names a Recommendation but the body does not start with "Recommendation"
        kind = "recommendation"
        flags.append("body does not start with 'Recommendation'")
    return Citation(
        target_key=reference_key_to_doc_id(key),
        target_kind=kind,
        year=year.group(1) if year else None,
        title=norm_ws(title.group(1)).rstrip(".") if title else None,
        flags=tuple(flags),
        **common,
    )


def _itu_citation(key_match: re.Match[str] | None, body_match: re.Match[str], body: str, common: dict) -> Citation:
    doc_word, body_sector, number, revision, alias_part, year = body_match.groups()
    flags: list[str] = []
    sector = body_sector or (key_match.group(1) if key_match else None)
    if not body_sector:
        flags.append("body names no sector" if sector else "neither key nor body names a sector")
    body_ids = [f"ITU-{sector} {n}" for n in [number, *(a for a in alias_part.split("/") if a)]]
    if len(body_ids) > 1:
        flags.append(f"dual-numbered ({'/'.join(body_ids)})")
    rest = body[body_match.end() :]
    component = None
    component_match = _COMPONENT_RE.match(rest)
    if component_match:
        component = f"{_COMPONENT_ABBR[component_match.group(1)]}{component_match.group(2)}"
        rest = rest[component_match.end() :]
    if revision is None and key_match and key_match.group(3) is not None:
        revision = key_match.group(3)
    if doc_word == "Report":
        target_key, kind = f"ITU-{sector} Report {number}", "report"
    else:
        kind = "recommendation"
        key_id = f"ITU-{key_match.group(1)} {key_match.group(2)}" if key_match else None
        target_key = key_id or body_ids[0]
        if key_id and key_id not in body_ids:
            flags.append(f"key and body name different documents (body: {body_ids[0]})")
    return Citation(
        target_key=target_key,
        target_kind=kind,
        revision=f"{number}-{revision}" if revision is not None else None,
        year=year,
        component=component,
        title=norm_ws(rest.lstrip(" ,.;:")).rstrip(".") or None,
        flags=tuple(flags),
        **common,
    )


# ---------------------------------------------------------------------------------------
# definitions
# ---------------------------------------------------------------------------------------


def parse_definitions(lines: list[PageLine]) -> tuple[list[Definition], list[str]]:
    """Definitions of clause 3 (the lines between its heading and the clause 4 heading)."""
    entries: list[tuple[str, int, list[str]]] = []
    in_entry = False
    for page, line in lines:
        if _SUBCLAUSE_RE.match(line):
            in_entry = False  # the heading "3.2" and its title lines end the last 3.1 entry
            continue
        m = _DEFINITION_NUMBER_RE.match(line)
        if m:
            entries.append((m.group(1), page, [m.group(2)] if m.group(2) else []))
            in_entry = True
        elif in_entry:
            entries[-1][2].append(line)
    definitions: list[Definition] = []
    flags: list[str] = []
    for clause_ref, page, parts in entries:
        text = norm_ws(" ".join(parts))
        definition = parse_definition(clause_ref, text, page)
        if definition is None:
            flags.append(f"clause {clause_ref}: definition not parsed")
            continue
        definitions.append(definition)
        if definition.source_key and f"[{definition.source_key}]" not in text:
            flags.append(f"clause {clause_ref}: source key printed without its opening bracket")
    return definitions, flags


def parse_definition(clause_ref: str, text: str, page: int) -> Definition | None:
    """`<term> [(<abbr>)] [[<source key>]] [(Based on [<key>])]: <text> [NOTE ...]`.

    Notes are not part of the stored text: documents that quote the same definition copy
    different subsets of its notes, which would hide that the definitions agree.
    """
    m = _DEFINITION_RE.match(text)
    if not m:
        return None
    body = m.group("text").strip()
    based = m.group("based")
    leading = _LEADING_BASED_ON_RE.match(body)  # "IMT-2020: (Based on [ITU-R M.2083-0]) Systems, ..."
    if leading:
        based = based or leading.group(1)
        body = body[leading.end() :]
    term = m.group("term").strip()
    return Definition(
        term=term,
        term_normalized=_TRAILING_ABBREVIATION_RE.sub("", term).lower(),
        clause_ref=clause_ref,
        text=_NOTE_SPLIT_RE.split(body)[0].strip(),
        source_key=m.group("source") or m.group("unbracketed"),
        based_on=_based_on_key(based) if based else None,
        page=page,
    )


def _based_on_key(based: str) -> str:
    bracket = re.search(r"\[([^\]]+)\]", based)
    if bracket:
        return bracket.group(1)
    return re.sub(r"^\(?[Bb]ased on\s*", "", based).rstrip(")").strip()
