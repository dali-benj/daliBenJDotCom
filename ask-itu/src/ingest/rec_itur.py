"""ITU-R Recommendation parser: citations with the section they sit in (REQ-SW-005, REQ-FN-305).

ITU-R Recommendations have no references clause and no definitions clause. A citation is any
"ITU-R <series>.<number>[-<revision>]" or "ITU-T <letter>.<number>" in the text, and its weight
comes from the section, which is this project's classification rule and not an ITU label:

* Normative   : `recommends`, and the body of an Annex, Attachment or Appendix.
* Informative : the related-documents list, front matter (scope, keywords), `considering`,
  `recognizing`, `noting`, and page footnotes.

The section name is stored with every edge so the rule can be changed without re-parsing.
The "ITU-R" prefix is required: without it, figure labels ("M.2083-01") and URLs match.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .rec_common import (
    DOT_LEADER_RE,
    INFORMATIVE,
    NORMATIVE,
    PAGE_NUMBER_RE,
    Citation,
    RecExtraction,
    norm_ws,
    page_lines,
)

SectionLine = tuple[int, str, str]  # (1-based PDF page, section, line)

_FIRST_BODY_PAGE = 3  # page 1 is the cover, page 2 the foreword whose series table lists every series letter
_RUNNING_HEADER_RE = re.compile(r"^Rec\.\s+ITU-R\s+[A-Z]+\.\d+(?:-\d+)?\s*$")
_FOOTNOTE_RULE_RE = re.compile(r"^_{8,}$")
_ASSEMBLY = "the itu radiocommunication assembly"
_PREAMBLE_WORDS = frozenset({
    "considering", "considering further", "further considering",
    "recognizing", "recognizing further", "further recognizing",
    "noting", "noting further", "further noting",
    "recommends", "further recommends", "invites", "emphasizing",
})  # fmt: skip
# A trailing digit on an annex heading is a footnote marker: "Attachment 15" is Attachment 1, footnote 5.
_ANNEX_RE = re.compile(r"^(Annex|Attachment|Appendix)(?:\s+(\d{1,2}|[A-Z]))?(?:\s+to\s+Annex\s+\d+)?\s*\d?$")
_RELATED_RE = re.compile(
    r"^(?:\d+\s+)?Related\s+(?:ITU[\- ]?R?\s+)?(?:Recommendations|documents?|documentation|Reports)", re.IGNORECASE
)
_RELATED_HEADING_MAX_LEN = 90
_OLD_LAYOUT_CLAUSE_RE = re.compile(r"^\d+\s+(Introduction|Scope|Considerations)$")
_NORMATIVE_SECTIONS = ("recommends", "further recommends", "annex", "attachment", "appendix", "body")
_SECTION_LABELS = {
    "front": "Front matter",
    "related": "Related documents",
    "preamble": "Preamble",
    "footnote": "Footnote",
    "body": "Body",
}

_SERIES = r"(?:BO|BR|BS|BT|F|M|P|RA|RS|S|SA|SF|SM|SNG|TF|V)"
# The lookaheads reject figure numbers and decimals but accept a full stop that ends a sentence.
ITU_R_CITATION_RE = re.compile(rf"ITU-R\s+({_SERIES})\.\s?(\d{{3,4}})(?:-(\d{{1,2}}))?(?!\d)(?!\.\d)")
ITU_T_CITATION_RE = re.compile(r"ITU-T\s+([A-Z])\.(\d{1,4}(?:\.\d+)?)")
_KIND_WORD_RE = re.compile(
    r"(Recommendations?|Recs?\.|Reports?|Handbooks?|Questions?|Resolutions?|Opinions?)(?![a-z])"
)
_KIND_LOOKBACK_CHARS = 200
_ENUMERATION_FILLER_RE = re.compile(r"ITU-R|\band\b|\bor\b|[,;()/\s]|\bRec\.|\d")
_ENUMERATION_MAX_OTHER_CHARS = 12
_SENTENCE_END_RE = re.compile(r"(?<!Rec\.)(?<!Recs\.)(?<!No\.)(?<!Nos\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.;])\s+(?=[A-Z(])")
_EXCERPT_REACH = 240
_EXCERPT_FALLBACK = 120


def parse_itu_r(doc: Any, own_doc_id: str) -> RecExtraction:
    """Extract citations from an open PyMuPDF document."""
    pages = ((number, page_lines(page)) for number, page in enumerate(doc, start=1) if number >= _FIRST_BODY_PAGE)
    return extract_itu_r(label_sections(pages), own_doc_id)


def label_sections(pages: Iterable[tuple[int, list[str]]]) -> list[SectionLine]:
    """Attach a section to every body line.

    Sections: front | related | preamble | considering ... | recommends | annex N | attachment N |
    footnote | body (pre-2010 layout with numbered clauses before the Assembly text).
    Tables of contents sit inside body pages, so dot-leader lines are removed one by one.
    """
    section, in_preamble, seen_assembly = "front", False, False
    out: list[SectionLine] = []
    for page, lines in pages:
        after_toc_line = False
        in_footnotes = False
        for raw in lines:
            line = norm_ws(raw)
            if _RUNNING_HEADER_RE.match(line):
                continue
            if _FOOTNOTE_RULE_RE.match(line):
                in_footnotes = True  # the rest of the page is footnote text
                continue
            if in_footnotes:
                out.append((page, "footnote", line))
                continue
            if DOT_LEADER_RE.search(line):
                after_toc_line = True
                continue
            if after_toc_line and PAGE_NUMBER_RE.match(line):
                after_toc_line = False
                continue
            after_toc_line = False
            key = line.lower().rstrip(" ,:")
            annex = _ANNEX_RE.match(line)
            if key.startswith(_ASSEMBLY):
                section, in_preamble, seen_assembly = "preamble", True, True
            elif in_preamble and key in _PREAMBLE_WORDS:
                section = key
            elif _RELATED_RE.match(line) and len(line) < _RELATED_HEADING_MAX_LEN:
                section = "related"
                in_preamble = in_preamble and seen_assembly
            elif seen_assembly and annex:
                section = (annex.group(1) + (f" {annex.group(2)}" if annex.group(2) else "")).lower()
                in_preamble = False
            elif not seen_assembly and section in ("front", "related") and _OLD_LAYOUT_CLAUSE_RE.match(line):
                section = "body"
            out.append((page, section, line))
    return out


def extract_itu_r(lines: list[SectionLine], own_doc_id: str) -> RecExtraction:
    """One citation per (target, revision, ref_type): the first occurrence, with its section and page."""
    result = RecExtraction()
    seen: set[tuple[str, str | None, str]] = set()
    for page, section, text in _section_texts(lines):
        for citation, kind_inferred in find_citations(text, section, page):
            if citation.target_key == own_doc_id:
                continue
            key = (citation.target_key, citation.revision, citation.ref_type)
            if key in seen:
                continue
            seen.add(key)
            result.citations.append(citation)
            if kind_inferred:
                result.flags.append(
                    f"{citation.section}, page {page}: no 'Recommendation' or 'Report' before "
                    f"{citation.target_key}; read as a Recommendation"
                )
    return result


def _section_texts(lines: list[SectionLine]) -> list[tuple[int, str, str]]:
    """Join consecutive lines of one page and section, so a citation wrapped across lines matches."""
    groups: list[tuple[int, str, list[str]]] = []
    for page, section, line in lines:
        if groups and groups[-1][0] == page and groups[-1][1] == section:
            groups[-1][2].append(line)
        else:
            groups.append((page, section, [line]))
    return [(page, section, " ".join(parts)) for page, section, parts in groups]


def find_citations(text: str, section: str, page: int) -> list[tuple[Citation, bool]]:
    """Citations in one block of text, in text order, each with "document kind was assumed"."""
    ref_type = ref_type_for(section)
    label = section_label(section)
    found: list[tuple[int, Citation, bool]] = []
    for m in ITU_R_CITATION_RE.finditer(text):
        kind = _document_kind(text, m.start())
        if kind not in (None, "Recommendation", "Report"):
            continue  # Questions, Resolutions, Handbooks and Opinions are not graph nodes
        number = f"{m.group(1)}.{m.group(2)}"
        citation = Citation(
            target_key=f"ITU-R Report {number}" if kind == "Report" else f"ITU-R {number}",
            target_kind="report" if kind == "Report" else "recommendation",
            ref_type=ref_type,
            section=label,
            page=page,
            excerpt=excerpt_around(text, m.start(), m.end()),
            revision=f"{number}-{m.group(3)}" if m.group(3) else None,
        )
        found.append((m.start(), citation, kind is None))
    for m in ITU_T_CITATION_RE.finditer(text):
        citation = Citation(
            target_key=f"ITU-T {m.group(1)}.{m.group(2)}",
            target_kind="recommendation",
            ref_type=ref_type,
            section=label,
            page=page,
            excerpt=excerpt_around(text, m.start(), m.end()),
        )
        found.append((m.start(), citation, False))
    return [(citation, inferred) for _pos, citation, inferred in sorted(found, key=lambda item: item[0])]


def ref_type_for(section: str) -> str:
    return NORMATIVE if section in _NORMATIVE_SECTIONS or section.split()[0] in _NORMATIVE_SECTIONS else INFORMATIVE


def section_label(section: str) -> str:
    """Name stored in citation_edges.source_section: "Annex 1", "recommends", "Related documents"."""
    if section in _SECTION_LABELS:
        return _SECTION_LABELS[section]
    if section.split()[0] in ("annex", "attachment", "appendix"):
        return section.capitalize()
    return section


def _document_kind(text: str, position: int) -> str | None:
    """Nearest preceding "Recommendation(s)", "Rec.", "Report(s)" ..., valid across an enumeration
    such as "Recommendations ITU-R M.1457, ITU-R M.2012 and ITU-R M.2150". None when no word applies."""
    before = text[max(0, position - _KIND_LOOKBACK_CHARS) : position]
    words = list(_KIND_WORD_RE.finditer(before))
    if not words:
        return None
    between = ITU_R_CITATION_RE.sub("", before[words[-1].end() :] + "ITU-R")
    if len(_ENUMERATION_FILLER_RE.sub("", between)) > _ENUMERATION_MAX_OTHER_CHARS:
        return None
    word = words[-1].group(1)
    return "Recommendation" if word.startswith("Rec") else word.rstrip("s")


def excerpt_around(text: str, start: int, end: int) -> str:
    """The sentence that holds text[start:end]; in running table text, a window cut at word boundaries."""
    left = max(0, start - _EXCERPT_REACH)
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(text, left, start)]
    if ends:
        left = ends[-1]
    else:
        left = max(0, start - _EXCERPT_FALLBACK)
        while left > 0 and text[left - 1] != " ":
            left -= 1
    stop = _SENTENCE_END_RE.search(text, end, min(len(text), end + _EXCERPT_REACH))
    if stop:
        right = stop.start()
    else:
        right = min(len(text), end + _EXCERPT_FALLBACK)
        while right < len(text) and text[right] != " ":
            right += 1
    return text[left:right].strip()
