"""Text rules for Radio Regulations Article 5 (REQ-FN-305: deterministic regular expressions).

Everything here is pure: it takes strings or `Span` records and returns data, so the rules are
unit-tested without a PDF. `rr_parser` supplies the spans from PyMuPDF.

Layout facts these rules rely on (Radio Regulations 2024, Volume 1, verified on the PDF):
* Bands use an ASCII space as thousands separator and an ASCII hyphen: "3 400-3 600".
* In a table cell, a wrapped service line is indented by about 6 pt. The indent is the only
  signal that separates a wrapped service footnote from a band footnote at the bottom of a cell.
* PRIMARY services are printed in capitals, secondary services in normal case.
* Two SymbolMT glyphs come out with wrong code points, and the "2" of "m2" is a superscript span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FOOTNOTE_ID = r"5\.\d{1,3}[A-Z]{0,2}"
FOOTNOTE_TOKEN_RE = re.compile(rf"^{FOOTNOTE_ID}$")
BAND_RE = re.compile(r"^(\d[\d ]*(?:\.\d+)?)-(\d[\d ]*(?:\.\d+)?)$")
PAGE_HEADING_RE = re.compile(r"^(\d[\d ]*(?:\.\d+)?)-(\d[\d ]*(?:\.\d+)?) (kHz|MHz|GHz)$")
PAGE_LABEL_RE = re.compile(r"^RR5-\d+$")
FOOTER_RE = re.compile(r"^\u2013 \d+ \u2013$")
PAGE_NOTE_RULE_RE = re.compile(r"^_{5,}$")
WRC_TAG_RE = re.compile(r"\((WRC-\d{2,4})\)$")
UNIT_TO_MHZ = {"kHz": 0.001, "MHz": 1.0, "GHz": 1000.0}

# SymbolMT glyphs that PyMuPDF returns with the wrong code point: en dash and middle dot.
_SYMBOL_FIXES = {"\x10": "\u2013", "\x98": "\u00b7"}
_SUPERSCRIPTS = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")
_SUPERSCRIPT_FLAG = 1
_SUPERSCRIPT_MAX_SIZE = 6.0  # body text is 7.0 pt, superscripts 4.6 pt
_WRAP_INDENT_PT = 3.0  # wrapped lines are indented 6 pt; column x positions vary by under 1 pt
_BASELINE_TOLERANCE_PT = 1.5
# Nos. 5.1 to 5.52 are provisions of Sections I to III; the footnotes to the Table start at 5.53.
_FIRST_TABLE_FOOTNOTE = 53


@dataclass(frozen=True)
class Span:
    """One text run of the PDF with the attributes the rules need."""

    text: str
    font: str
    size: float
    flags: int
    x: float  # origin (baseline start)
    y: float  # origin (baseline)
    top: float  # bbox y0

    @property
    def bold(self) -> bool:
        return "Bold" in self.font

    @property
    def italic(self) -> bool:
        return "Italic" in self.font


@dataclass(frozen=True)
class Service:
    name: str
    category: str  # "primary" | "secondary"
    footnotes: tuple[str, ...]


@dataclass(frozen=True)
class CellContent:
    services: tuple[Service, ...]
    band_footnotes: tuple[str, ...]
    problems: tuple[str, ...]


# ---------------------------------------------------------------------------------------
# spans and lines
# ---------------------------------------------------------------------------------------


def clean_span_text(span: Span) -> str:
    """Span text with the SymbolMT code points fixed and superscript digits as Unicode superscripts."""
    text = span.text
    if span.font.startswith("Symbol"):
        text = "".join(_SYMBOL_FIXES.get(ch, ch) for ch in text)
    if span.flags & _SUPERSCRIPT_FLAG and span.size < _SUPERSCRIPT_MAX_SIZE and text.strip():
        text = text.translate(_SUPERSCRIPTS)
    return text


def line_text(spans: list[Span]) -> str:
    """Text of one line. Whitespace-only spans are kept: dropping them glues "5.434A" to "5.434B"."""
    return "".join(clean_span_text(s) for s in spans)


def collapse_ws(text: str) -> str:
    return " ".join(text.split())


def join_wrapped(parts: list[str]) -> str:
    """Join the lines of a paragraph with one space.

    A line that ends with a hyphen is joined without a space and keeps the hyphen: Article 5 has
    no automatic hyphenation, every line-end hyphen is a real one ("space-to-" + "Earth").
    """
    out = ""
    for part in parts:
        part = collapse_ws(part)
        if not part:
            continue
        if not out:
            out = part
        elif out.endswith("-") and not out.endswith(" -"):
            out += part
        else:
            out += " " + part
    return out


def group_by_baseline(spans: list[Span]) -> list[list[Span]]:
    """Visual lines of a table cell: spans grouped by baseline, top to bottom, left to right."""
    lines: list[list[Span]] = []
    for span in sorted(spans, key=lambda s: (s.y, s.x)):
        if lines and abs(lines[-1][0].y - span.y) <= _BASELINE_TOLERANCE_PT:
            lines[-1].append(span)
        else:
            lines.append([span])
    for line in lines:
        line.sort(key=lambda s: s.x)
    return lines


# ---------------------------------------------------------------------------------------
# bands
# ---------------------------------------------------------------------------------------


def parse_number(text: str) -> float:
    return float(text.replace(" ", ""))


def parse_band(text: str) -> tuple[float, float] | None:
    """"3 400-3 600" -> (3400.0, 3600.0). The unit comes from the page heading, not the cell."""
    m = BAND_RE.match(text.strip())
    return (parse_number(m.group(1)), parse_number(m.group(2))) if m else None


def parse_page_heading(text: str) -> tuple[float, float, str] | None:
    """"2 700-3 600 MHz" -> (2700.0, 3600.0, "MHz")."""
    m = PAGE_HEADING_RE.match(text.strip())
    return (parse_number(m.group(1)), parse_number(m.group(2)), m.group(3)) if m else None


def overlaps(start: float, end: float, low: float, high: float) -> bool:
    """Strict overlap: a band that only touches the slice boundary is outside the slice."""
    return start < high and end > low


# ---------------------------------------------------------------------------------------
# table cells
# ---------------------------------------------------------------------------------------


def parse_cell_lines(lines: list[tuple[float, str]]) -> CellContent:
    """Turn the visual lines of one cell (x of the first glyph, text) into services and band footnotes.

    The band heading must already be removed. A line indented past the cell's left edge continues
    the previous line. A line made only of footnote numbers is a band footnote line; otherwise the
    words before the first footnote number are the service and the numbers after it belong to it.
    """
    problems: list[str] = []
    lines = [(x, collapse_ws(text)) for x, text in lines if text.strip()]
    if not lines:
        return CellContent((), (), ("empty cell",))
    left_edge = min(x for x, _ in lines)
    logical: list[str] = []
    for x, text in lines:
        if x > left_edge + _WRAP_INDENT_PT and logical:
            previous = logical[-1]
            logical[-1] = previous + text if previous.endswith("-") else f"{previous} {text}"
        else:
            logical.append(text)
    services: list[Service] = []
    band_footnotes: list[str] = []
    for text in logical:
        tokens = text.split()
        first = next((i for i, tok in enumerate(tokens) if FOOTNOTE_TOKEN_RE.match(tok)), len(tokens))
        name_tokens, tail = tokens[:first], tokens[first:]
        footnotes = tuple(tok for tok in tail if FOOTNOTE_TOKEN_RE.match(tok))
        if len(footnotes) != len(tail):
            problems.append(f"words after a footnote number in {text!r}")
        if not name_tokens:
            band_footnotes.extend(footnotes)
            continue
        category = "primary" if name_tokens[0].isupper() else "secondary"
        services.append(Service(" ".join(name_tokens), category, footnotes))
    return CellContent(tuple(services), tuple(band_footnotes), tuple(problems))


def ordered_union(*groups: tuple[str, ...] | list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for group in groups:
        for item in group:
            seen.setdefault(item)
    return list(seen)


# ---------------------------------------------------------------------------------------
# footnote text
# ---------------------------------------------------------------------------------------


def footnote_sort_key(footnote_id: str) -> tuple[int, str]:
    """Order of the Table: 5.149, 5.282, 5.429, 5.429A ..."""
    number = re.match(r"5\.(\d+)", footnote_id)
    return (int(number.group(1)) if number else 0, footnote_id)


def wrc_tag(text: str) -> str | None:
    """Conference tag at the end of a footnote: "... service. (WRC-23)" -> "WRC-23"."""
    m = WRC_TAG_RE.search(text)
    return m.group(1) if m else None


_COUNTRY_LIST_RE = re.compile(
    r"(?:^|: |\. )(?:[Ii]n the following countries (?:of|in) Region [123]: |[Ii]n )"
    r"(?P<list>(?!Regions? \d|the (?:frequency )?bands? )[A-Z\u00c0-\u00ddt][^:]*?)"
    r",? (?=the (?:frequency )?bands? \d|the use of the|the allocation of the|in the (?:frequency )?band \d)"
)
# Names that contain " and ": they must survive the split of "A, B and C".
_NAMES_WITH_AND = (
    "Sao Tome and Principe",
    "Sao Tom\u00e9 and Principe",
    "Trinidad and Tobago",
    "Bosnia and Herzegovina",
    "Antigua and Barbuda",
    "Saint Kitts and Nevis",
    "Saint Vincent and the Grenadines",
    "departments and communities",
    "countries and territories",
)
_AND_PLACEHOLDER = " \x00 "


def extract_countries(text: str) -> list[str]:
    """Country names of the footnote's first country list, as printed.

    Order follows the treaty (French alphabetical). A leading "the " and a trailing "*" are
    removed. Footnotes that name only Regions return an empty list.
    """
    m = _COUNTRY_LIST_RE.search(text)
    if not m:
        return []
    segment = m.group("list")
    for name in _NAMES_WITH_AND:
        segment = segment.replace(name, name.replace(" and ", _AND_PLACEHOLDER))
    names = [part for chunk in segment.split(", ") for part in chunk.split(" and ")]
    return [_clean_country(name) for name in names if name.strip()]


def _clean_country(name: str) -> str:
    name = name.replace(_AND_PLACEHOLDER, " and ").strip()
    return name.removeprefix("the ").removesuffix("*").strip()


_PROVISION = r"\d+\.\d+[A-Z]*(?:\.\d+)?"
_PROVISION_RE = re.compile(_PROVISION)
_NO_RE = re.compile(
    rf"\bNos?\.\s+({_PROVISION}(?:(?:,\s+|\s+and\s+|\s+to\s+|\s+or\s+)(?:No\.\s+)?{_PROVISION})*)"
)
_RESOLUTION_ITEM = r"(\d+[A-Z]?)\s+\(((?:Rev\.\s?)?(?:WRC|WARC|Mob|Orb)-\d{2,4}|Rev\.\s?[A-Z][a-z]+, \d{4})\)"
_RESOLUTION_ITEM_RE = re.compile(_RESOLUTION_ITEM)
_RESOLUTION_LIST_RE = re.compile(
    rf"\bResolutions?\s+({_RESOLUTION_ITEM}(?:(?:,\s+|\s+and\s+){_RESOLUTION_ITEM})*)"
)
# Only the plural form takes a list ("Articles 31 and 52"): after a singular, "and 5" is not a reference.
_NUMBER_LIST = r"(\d+[A-Z]?(?:(?:,\s+|\s+and\s+)\d+[A-Z]?\b)*)"
_ARTICLE_RE = re.compile(rf"\bArticle\s+(\d+[A-Z]?)\b|\bArticles\s+{_NUMBER_LIST}")
_APPENDIX_RE = re.compile(rf"\bAppendix\s+(\d+[A-Z]?)\b|\bAppendices\s+{_NUMBER_LIST}")
_TABLE_RE = re.compile(r"\bTable\s+(\d+-\d+)\b")
_RECOMMENDATION_RE = re.compile(r"\bRecommendations?\s+(ITU-R\s+[A-Z]{1,3}\.\d+(?:-\d+)?)")
_LIST_NUMBER_RE = re.compile(r"\d+[A-Z]?")


def is_table_footnote(provision: str) -> bool:
    """True for "5.430A" (a footnote to the Table), False for "5.33" or "9.21" (other provisions)."""
    m = re.fullmatch(r"5\.(\d+)[A-Z]{0,2}", provision)
    return bool(m) and int(m.group(1)) >= _FIRST_TABLE_FOOTNOTE


def extract_cross_refs(text: str) -> dict[str, list[str]]:
    """References a footnote makes, in printed order and without repeats.

    `footnotes` holds the "No." references that are footnotes to the Table (5.53 and above);
    `provisions` holds every other "No." reference. A range "Nos. 5.28 to 5.31" yields its two
    end points. The trailing "(WRC-23)" tag and "(Edition of 2004)" are not references.
    """
    numbers: list[str] = []
    for m in _NO_RE.finditer(text):
        numbers.extend(_PROVISION_RE.findall(m.group(1)))
    resolutions = [
        f"{number} ({tag})"
        for m in _RESOLUTION_LIST_RE.finditer(text)
        for number, tag in _RESOLUTION_ITEM_RE.findall(m.group(1))
    ]
    return {
        "provisions": ordered_union([n for n in numbers if not is_table_footnote(n)]),
        "footnotes": ordered_union([n for n in numbers if is_table_footnote(n)]),
        "articles": _numbers_after(_ARTICLE_RE, text),
        "resolutions": ordered_union(resolutions),
        "tables": ordered_union(_TABLE_RE.findall(text)),
        "appendices": _numbers_after(_APPENDIX_RE, text),
        "recommendations": ordered_union([collapse_ws(r) for r in _RECOMMENDATION_RE.findall(text)]),
    }


def _numbers_after(pattern: re.Pattern[str], text: str) -> list[str]:
    found = [m.group(1) or m.group(2) for m in pattern.finditer(text)]
    return ordered_union([n for numbers in found for n in _LIST_NUMBER_RE.findall(numbers)])
