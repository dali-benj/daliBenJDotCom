"""Records and page reading shared by the ITU-T and ITU-R Recommendation parsers (REQ-FN-305)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Verified zones: ITU-T footer block starts at y 801 of 842, ITU-R running header block ends at
# y 50, body text starts at y 57. Blocks are used instead of a footer regex because a regex on
# adjacent lines also removed clause numbers ("3" above "Definitions").
_HEADER_ZONE_PT = 52.0
_FOOTER_ZONE_PT = 45.0

DOT_LEADER_RE = re.compile(r"\.{5,}")
PAGE_NUMBER_RE = re.compile(r"^(?:\d{1,3}|[ivxlc]{1,6})$")

NORMATIVE = "Normative"
INFORMATIVE = "Informative"


@dataclass(frozen=True)
class Citation:
    """One citation as written in a source PDF, before the target and its edition are resolved."""

    target_key: str  # identity as cited: "ITU-T Y.3150", "ITU-R Report M.2039", "3GPP TS 22.261"
    target_kind: str  # "recommendation" | "report" | "external"
    ref_type: str  # NORMATIVE | INFORMATIVE
    section: str  # "clause 2", "Bibliography", "Annex 1", "recommends" ...
    page: int  # 1-based PDF page
    excerpt: str  # verbatim line
    revision: str | None = None  # ITU-R revision as cited: "M.2150-2"
    year: str | None = None  # year in parentheses: "2018"
    component: str | None = None  # "Cor.1", "Amd.2"
    title: str | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Definition:
    term: str
    term_normalized: str
    clause_ref: str
    text: str
    source_key: str | None  # "ITU-T Y.3100" when clause 3.1 quotes another document
    based_on: str | None  # "ITU-R M.2083-0" from "(Based on [ITU-R M.2083-0])"
    page: int


@dataclass
class RecExtraction:
    citations: list[Citation] = field(default_factory=list)
    definitions: list[Definition] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)  # source-document errors and parser notes


def norm_ws(text: str) -> str:
    """Collapse whitespace; map no-break space and the non-breaking hyphens to their ASCII forms."""
    text = text.replace("\xa0", " ").replace("\u2011", "-").replace("\u2010", "-")
    return re.sub(r"\s+", " ", text).strip()


def page_lines(page: Any) -> list[str]:
    """Body lines of a PyMuPDF page in content order, without running header and footer blocks."""
    height = page.rect.height
    lines: list[str] = []
    for _x0, y0, _x1, y1, text, _number, block_type in page.get_text("blocks"):
        if block_type != 0 or y1 <= _HEADER_ZONE_PT or y0 >= height - _FOOTER_ZONE_PT:
            continue
        for line in text.split("\n"):
            line = line.replace("\xa0", " ").strip()
            if line:
                lines.append(line)
    return lines
