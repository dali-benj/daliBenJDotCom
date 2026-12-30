"""Radio Regulations Article 5 extraction with PyMuPDF (REQ-SW-005, REQ-FN-305, SRS 7.3 item 1).

Method (the only one of four tried that reads merged cells correctly):
1. A table page is a page whose first bold line is a band heading such as "2 700-3 600 MHz".
2. `page.find_tables()` gives cell rectangles that follow the drawn borders. A body cell belongs
   to every "Region n" header cell it overlaps horizontally by more than half, so the merged
   3 700-4 200 MHz cell yields a Region 2 row and a Region 3 row.
3. Cell text comes from the page's spans, assigned to a cell by span origin (`rr_text` rules).
4. Footnote paragraphs start with a bold footnote number at the left margin and run to the next
   number, the page-note rule, a table page, or the end of Article 5. Lines are read in
   content-stream order: sorting by position would interleave the three-column list in 5.149.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .rr_text import (
    FOOTER_RE,
    FOOTNOTE_TOKEN_RE,
    PAGE_LABEL_RE,
    PAGE_NOTE_RULE_RE,
    UNIT_TO_MHZ,
    Service,
    Span,
    collapse_ws,
    extract_countries,
    extract_cross_refs,
    footnote_sort_key,
    group_by_baseline,
    join_wrapped,
    line_text,
    ordered_union,
    overlaps,
    parse_band,
    parse_cell_lines,
    parse_page_heading,
    wrc_tag,
)

_HEADER_ZONE_PT = 40.0  # running header "CHAPTER II – Frequencies ... RR5-91" sits above this y
_HEADING_ZONE_PT = 80.0  # the band heading of a table page sits above this y
_MARGIN_X_PT = 45.0  # footnote numbers start at x 39.9; table cell text starts at x 48.9 or more
_REGION_OVERLAP = 0.5


@dataclass(frozen=True)
class AllocationRow:
    freq_start_mhz: float
    freq_end_mhz: float
    region: str
    band_label: str
    services: tuple[Service, ...]
    band_footnotes: tuple[str, ...]
    source_page: str  # printed label, "RR5-91"
    pdf_page: int  # 1-based

    @property
    def footnote_ids(self) -> list[str]:
        """Service footnotes then band footnotes, in printed order, without repeats."""
        return ordered_union(*(s.footnotes for s in self.services), self.band_footnotes)


@dataclass(frozen=True)
class Footnote:
    footnote_id: str
    verbatim_text: str
    countries: tuple[str, ...]
    cross_refs: dict[str, list[str]]
    source_page: str
    pdf_page: int
    wrc_tag: str | None
    lead_in: str | None
    page_note: str | None


@dataclass
class RrExtraction:
    rows: list[AllocationRow] = field(default_factory=list)
    footnotes: list[Footnote] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


@dataclass
class _Paragraph:
    """A footnote while its lines are being collected."""

    footnote_id: str
    page_index: int
    page_label: str
    parts: list[str] = field(default_factory=list)
    lead_in: str | None = None


def parse_radio_regulations(pdf_path: Path, slice_start_mhz: float, slice_end_mhz: float) -> RrExtraction:
    """Allocation rows that overlap the slice and every footnote those rows reference."""
    result = RrExtraction()
    with pymupdf.open(pdf_path) as doc:
        first, last = _article_5_pages(doc)
        pages = {index: _page_lines(doc[index]) for index in range(first, last)}
        for index, lines in pages.items():
            heading = _table_heading(lines)
            if heading and overlaps(heading[0] * UNIT_TO_MHZ[heading[2]], heading[1] * UNIT_TO_MHZ[heading[2]],
                                    slice_start_mhz, slice_end_mhz):
                rows = _table_rows(doc[index], index, lines, heading[2], result.problems)
                result.rows.extend(
                    r for r in rows if overlaps(r.freq_start_mhz, r.freq_end_mhz, slice_start_mhz, slice_end_mhz)
                )
        result.rows.sort(key=lambda r: (r.freq_start_mhz, r.freq_end_mhz, r.region))
        referenced = ordered_union(*(row.footnote_ids for row in result.rows))
        paragraphs, page_notes = _footnote_paragraphs(pages, result.problems, set(referenced))
    for footnote_id in sorted(referenced, key=footnote_sort_key):
        paragraph = paragraphs.get(footnote_id)
        if paragraph is None:
            result.problems.append(f"footnote {footnote_id} is referenced by the table but has no paragraph")
            continue
        result.footnotes.append(_build_footnote(paragraph, page_notes))
    return result


# ---------------------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------------------


def _article_5_pages(doc: pymupdf.Document) -> tuple[int, int]:
    """0-based [first, end) page range of Article 5, from the PDF outline."""
    starts = {title.strip().upper(): page for _level, title, page in doc.get_toc()}
    try:
        first = next(page for title, page in starts.items() if title.startswith("ARTICLE 5"))
        end = next(page for title, page in starts.items() if title.startswith("ARTICLE 6"))
    except StopIteration as exc:
        raise ValueError("the PDF outline has no ARTICLE 5 / ARTICLE 6 entries") from exc
    return first - 1, end - 1


def _page_lines(page: pymupdf.Page) -> list[list[Span]]:
    """Native PyMuPDF lines in content-stream order. A native line keeps a superscript or an
    asterisk with the word it belongs to; regrouping by baseline would split them off."""
    lines: list[list[Span]] = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            spans = [
                Span(s["text"], s["font"], s["size"], s["flags"], s["origin"][0], s["origin"][1], s["bbox"][1])
                for s in line["spans"]
            ]
            if spans:
                lines.append(spans)
    return lines


def _page_label(lines: list[list[Span]]) -> str:
    for line in lines:
        for span in line:
            if span.top < _HEADER_ZONE_PT and PAGE_LABEL_RE.match(span.text.strip()):
                return span.text.strip()
    return ""


def _table_heading(lines: list[list[Span]]) -> tuple[float, float, str] | None:
    for line in lines:
        for span in line:
            if span.bold and span.top < _HEADING_ZONE_PT:
                heading = parse_page_heading(span.text)
                if heading:
                    return heading
    return None


# ---------------------------------------------------------------------------------------
# allocation table
# ---------------------------------------------------------------------------------------


def _table_rows(
    page: pymupdf.Page, page_index: int, lines: list[list[Span]], unit: str, problems: list[str]
) -> list[AllocationRow]:
    where = f"PDF page {page_index + 1}"
    tables = page.find_tables().tables
    if len(tables) != 1:
        problems.append(f"{where}: expected 1 table, found {len(tables)}")
        if not tables:
            return []
    cells = [pymupdf.Rect(cell) for cell in tables[0].cells if cell]
    spans = [span for line in lines for span in line]

    def spans_in(rect: pymupdf.Rect) -> list[Span]:
        # The origin is on the baseline, which can touch the cell's bottom border: test 2 pt above it.
        return [s for s in spans if rect.contains(pymupdf.Point(s.x, s.y - 2))]

    region_columns: dict[str, pymupdf.Rect] = {}
    for cell in cells:
        text = collapse_ws("".join(s.text for s in spans_in(cell)))
        if text in ("Region 1", "Region 2", "Region 3"):
            region_columns[text[-1]] = cell
    if sorted(region_columns) != ["1", "2", "3"]:
        problems.append(f"{where}: region header cells found: {sorted(region_columns)}")
        return []
    header_bottom = max(col.y1 for col in region_columns.values())
    label = _page_label(lines)
    rows: list[AllocationRow] = []
    for cell in sorted(cells, key=lambda r: (r.y0, r.x0)):
        if cell.y0 < header_bottom - 1:
            continue
        band, band_label, rest = _split_band(spans_in(cell))
        if band is None:
            problems.append(f"{where}: body cell without a band heading")
            continue
        content = parse_cell_lines(_cell_lines(rest))
        problems.extend(f"{where}, band {band_label}: {p}" for p in content.problems)
        for region, column in sorted(region_columns.items()):
            shared = min(cell.x1, column.x1) - max(cell.x0, column.x0)
            if shared > _REGION_OVERLAP * column.width:
                rows.append(
                    AllocationRow(
                        freq_start_mhz=band[0] * UNIT_TO_MHZ[unit],
                        freq_end_mhz=band[1] * UNIT_TO_MHZ[unit],
                        region=region,
                        band_label=band_label,
                        services=content.services,
                        band_footnotes=content.band_footnotes,
                        source_page=label,
                        pdf_page=page_index + 1,
                    )
                )
    return rows


def _split_band(spans: list[Span]) -> tuple[tuple[float, float] | None, str, list[Span]]:
    """Separate the bold band heading of a cell from the rest of its spans."""
    band: tuple[float, float] | None = None
    band_label = ""
    rest: list[Span] = []
    for span in spans:
        parsed = parse_band(span.text) if span.bold and band is None else None
        if parsed:
            band, band_label = parsed, span.text.strip()
        else:
            rest.append(span)
    return band, band_label, rest


def _cell_lines(spans: list[Span]) -> list[tuple[float, str]]:
    """(x of the first printed glyph, text) for each visual line of a cell."""
    lines: list[tuple[float, str]] = []
    for line in group_by_baseline(spans):
        printed = [s for s in line if s.text.strip()]
        if printed:
            lines.append((printed[0].x, line_text(line)))
    return lines


# ---------------------------------------------------------------------------------------
# footnotes
# ---------------------------------------------------------------------------------------


def _footnote_start(line: list[Span]) -> str | None:
    first = line[0]
    text = first.text.strip()
    if first.bold and first.x < _MARGIN_X_PT and FOOTNOTE_TOKEN_RE.match(text):
        return text
    return None


def _footnote_paragraphs(
    pages: dict[int, list[list[Span]]], problems: list[str], wanted: set[str]
) -> tuple[dict[str, _Paragraph], dict[int, str]]:
    """Every footnote paragraph of Article 5 by number, and the page note of each page that has one."""
    found: dict[str, _Paragraph] = {}
    page_notes: dict[int, list[str]] = {}
    current: _Paragraph | None = None
    for index, lines in pages.items():
        label = _page_label(lines)
        if _table_heading(lines):
            current = None  # a table page starts with its table: no paragraph continues across it
        in_page_note = False
        for line in lines:
            if line[0].top < _HEADER_ZONE_PT:
                continue
            text = line_text(line).strip()
            if not text or FOOTER_RE.match(text):
                continue
            if PAGE_NOTE_RULE_RE.match(text):
                in_page_note, current = True, None
                continue
            if in_page_note:
                page_notes.setdefault(index, []).append(text)
                continue
            footnote_id = _footnote_start(line)
            if footnote_id:
                if footnote_id in found and footnote_id in wanted:
                    problems.append(f"footnote {footnote_id} starts twice (PDF page {index + 1})")
                current = _Paragraph(footnote_id, index, label)
                found[footnote_id] = current
                line = line[1:]  # the text starts on the same baseline, after the number
                if not line_text(line).strip():
                    continue
            if current is None:
                continue
            if line[0].bold and parse_page_heading(line_text(line)):
                current = None
                continue
            if not current.parts:
                current.lead_in = next((s.text.strip().rstrip(":").strip() for s in line if s.italic), None)
            current.parts.append(line_text(line))
    return found, {index: join_wrapped(parts) for index, parts in page_notes.items()}


def _build_footnote(paragraph: _Paragraph, page_notes: dict[int, str]) -> Footnote:
    text = join_wrapped(paragraph.parts)
    note = page_notes.get(paragraph.page_index) if "*" in text else None
    return Footnote(
        footnote_id=paragraph.footnote_id,
        verbatim_text=text,
        countries=tuple(extract_countries(text)),
        cross_refs=extract_cross_refs(text),
        source_page=paragraph.page_label,
        pdf_page=paragraph.page_index + 1,
        wrc_tag=wrc_tag(text),
        lead_in=paragraph.lead_in or None,
        page_note=note.removeprefix("*").strip() if note else None,
    )
