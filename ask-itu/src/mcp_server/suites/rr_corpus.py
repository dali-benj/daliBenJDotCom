"""Read-only access to the Radio Regulations slice of corpus.db, for Suite B.

Implements the data side of REQ-FN-201 (allocation rows), REQ-FN-202 (footnotes), REQ-FN-205
(the corpus boundary statement), REQ-DB-001 (nothing here writes) and REQ-QA-006 (every statement
uses bound parameters; lists of ids are passed as one JSON parameter and expanded with json_each).

The module returns typed records and never shapes an envelope: that is the job of `radio_regs`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ..governance import GatewayError, Provenance, VerificationStatus

SOURCE_SYSTEM = "ITU_RR_2024"
NOT_IN_CORPUS = "referenced, text not in the v1 corpus"

# A Radio Regulations provision number: Article, then the number inside it, then an optional letter suffix.
PROVISION_NUMBER = r"\d{1,2}\.\d{1,3}[A-Z]{0,2}"
_FOOTNOTE_ID = re.compile(PROVISION_NUMBER)
_ID_PREFIX = re.compile(r"^(?:RR\s*)?(?:(?:Nos?|Footnote)\b\.?\s*)?", re.IGNORECASE)

_META_KEYS = ("rr_edition", "rr_slice_start_mhz", "rr_slice_end_mhz", "rr_title", "rr_source_url")


def plain_number(value: float) -> str:
    """3400.0 -> "3400", 3345.8 -> "3345.8". Used in anchors."""
    return format(value, "f").rstrip("0").rstrip(".")


def printed_number(value: float) -> str:
    """3400.0 -> "3 400", the way the Table of Frequency Allocations prints thousands."""
    whole, _, fraction = plain_number(value).partition(".")
    grouped = f"{int(whole):,}".replace(",", " ")
    return f"{grouped}.{fraction}" if fraction else grouped


def allocation_anchor(start_mhz: float, end_mhz: float, region: str) -> str:
    return f"RR Art.5 {plain_number(start_mhz)}-{plain_number(end_mhz)} MHz R{region}"


def footnote_anchor(footnote_id: str) -> str:
    return f"RR {footnote_id}"


def normalize_footnote_id(raw: str) -> str | None:
    """ "No. 5.430A", "RR 5.430A" and " 5.430a " all give "5.430A". None when it is not a provision number."""
    candidate = _ID_PREFIX.sub("", raw.strip()).strip().upper()
    return candidate if _FOOTNOTE_ID.fullmatch(candidate) else None


def footnote_sort_key(footnote_id: str) -> tuple[int, int, str]:
    article, _, rest = footnote_id.partition(".")
    digits = re.match(r"\d+", rest)
    number = int(digits.group()) if digits else 0
    return int(article), number, (rest[digits.end() :] if digits else rest)


# --------------------------------------------------------------------------------------
# Corpus boundary (REQ-FN-205)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Boundary:
    """What the v1 corpus holds of the Radio Regulations, read from `corpus_meta`."""

    edition: str
    start_mhz: float
    end_mhz: float
    title: str
    source_url: str

    @property
    def statement(self) -> str:
        band = f"{printed_number(self.start_mhz)}-{printed_number(self.end_mhz)} MHz"
        return f"v1 corpus covers Article 5, {band}, Edition of {self.edition}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "edition": self.edition,
            "article": "5",
            "start_mhz": self.start_mhz,
            "end_mhz": self.end_mhz,
            "statement": self.statement,
            "source_url": self.source_url,
        }

    def overlaps(self, start_mhz: float, end_mhz: float) -> bool:
        return start_mhz < self.end_mhz and end_mhz > self.start_mhz

    def provenance(self, status: VerificationStatus, anchors: Iterable[str] = ()) -> Provenance:
        """Provenance block of every Suite B result. The official URL is listed only next to verified anchors."""
        verified = list(dict.fromkeys(anchors))
        return Provenance(
            source_system=SOURCE_SYSTEM,
            document_or_endpoint=f"Radio Regulations, Edition of {self.edition}, Volume 1, Article 5",
            edition_or_fetched_utc=self.edition,
            exact_anchors=[*verified, self.source_url] if verified else [],
            cache_status="LOCAL_CORPUS",
            verification_status=status,
        )


def load_boundary(meta: dict[str, str]) -> Boundary:
    missing = [key for key in _META_KEYS if not meta.get(key)]
    if missing:
        raise GatewayError(
            "CORPUS_UNAVAILABLE",
            "The local corpus has no Radio Regulations metadata.",
            hint="The operator must rebuild the corpus with the ingestion CLI (see README).",
            details=[
                {"field": key, "rule": "missing_corpus_meta", "message": "Key is absent"} for key in missing
            ],
            status_code=503,
        )
    return Boundary(
        edition=meta["rr_edition"],
        start_mhz=float(meta["rr_slice_start_mhz"]),
        end_mhz=float(meta["rr_slice_end_mhz"]),
        title=meta["rr_title"],
        source_url=meta["rr_source_url"],
    )


# --------------------------------------------------------------------------------------
# Allocation rows (REQ-FN-201)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Allocation:
    """One region cell of the Table of Frequency Allocations, as printed."""

    freq_start_mhz: float
    freq_end_mhz: float
    region: str
    band_label: str | None
    services: tuple[dict[str, Any], ...]  # {"name", "category": "primary" | "secondary", "footnotes": [...]}
    band_footnotes: tuple[str, ...]
    footnote_ids: tuple[str, ...]
    edition: str
    source_page: str
    pdf_page: int | None

    @property
    def anchor(self) -> str:
        return allocation_anchor(self.freq_start_mhz, self.freq_end_mhz, self.region)

    def as_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor,
            "band_label": self.band_label,
            "freq_start_mhz": self.freq_start_mhz,
            "freq_end_mhz": self.freq_end_mhz,
            "region": self.region,
            "services": list(self.services),
            "band_footnotes": list(self.band_footnotes),
            "footnote_ids": list(self.footnote_ids),
            "source_page": self.source_page,
            "pdf_page": self.pdf_page,
        }


def _allocation(row: sqlite3.Row) -> Allocation:
    return Allocation(
        freq_start_mhz=row["freq_start_mhz"],
        freq_end_mhz=row["freq_end_mhz"],
        region=row["region"],
        band_label=row["band_label"],
        services=tuple(json.loads(row["services_json"])),
        band_footnotes=tuple(json.loads(row["band_footnote_ids_json"])),
        footnote_ids=tuple(json.loads(row["footnote_ids_json"])),
        edition=row["edition"],
        source_page=row["source_page"],
        pdf_page=row["pdf_page"],
    )


_ALLOCATIONS_IN_RANGE = """
SELECT * FROM rr_allocations
WHERE freq_start_mhz < :end AND freq_end_mhz > :start AND (:region = 'All' OR region = :region)
ORDER BY freq_start_mhz, freq_end_mhz, region
"""

# A single frequency on a band edge belongs to both adjacent bands, so both comparisons are inclusive.
_ALLOCATIONS_AT_FREQUENCY = """
SELECT * FROM rr_allocations
WHERE freq_start_mhz <= :start AND freq_end_mhz >= :start AND (:region = 'All' OR region = :region)
ORDER BY freq_start_mhz, freq_end_mhz, region
"""


def find_allocations(
    conn: sqlite3.Connection, start_mhz: float, end_mhz: float | None, region: str
) -> list[Allocation]:
    """Rows that intersect the range, or that contain the frequency when `end_mhz` is None."""
    sql = _ALLOCATIONS_AT_FREQUENCY if end_mhz is None else _ALLOCATIONS_IN_RANGE
    params = {"start": start_mhz, "end": end_mhz, "region": region}
    return [_allocation(row) for row in conn.execute(sql, params)]


# --------------------------------------------------------------------------------------
# Footnotes (REQ-FN-202)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Footnote:
    footnote_id: str
    verbatim_text: str
    countries: tuple[str, ...]
    cross_refs: dict[str, list[str]]
    edition: str
    source_page: str
    pdf_page: int | None
    wrc_tag: str | None
    lead_in: str | None
    page_note: str | None

    @property
    def anchor(self) -> str:
        return footnote_anchor(self.footnote_id)


@dataclass(frozen=True)
class Attachment:
    """Where a footnote is printed in the Table: after a service name, or at the bottom of the cell."""

    allocation: Allocation
    service: str | None  # None = band footnote

    def as_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "anchor": self.allocation.anchor,
            "region": self.allocation.region,
            "attached_to": "band" if self.service is None else "service",
        }
        if self.service is not None:
            record["service"] = self.service
        return record


def _footnote(row: sqlite3.Row) -> Footnote:
    return Footnote(
        footnote_id=row["footnote_id"],
        verbatim_text=row["verbatim_text"],
        countries=tuple(json.loads(row["countries_json"])),
        cross_refs=json.loads(row["cross_refs_json"]),
        edition=row["edition"],
        source_page=row["source_page"],
        pdf_page=row["pdf_page"],
        wrc_tag=row["wrc_tag"],
        lead_in=row["lead_in"],
        page_note=row["page_note"],
    )


def footnotes_by_id(conn: sqlite3.Connection, footnote_ids: Sequence[str]) -> dict[str, Footnote]:
    rows = conn.execute(
        "SELECT * FROM rr_footnotes WHERE footnote_id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(footnote_ids)),),
    )
    return {row["footnote_id"]: _footnote(row) for row in rows}


def corpus_footnote_ids(conn: sqlite3.Connection) -> list[str]:
    ids = [row["footnote_id"] for row in conn.execute("SELECT footnote_id FROM rr_footnotes")]
    return sorted(ids, key=footnote_sort_key)


def attachments(conn: sqlite3.Connection, footnote_ids: Sequence[str]) -> dict[str, list[Attachment]]:
    """For each footnote, the allocation rows that carry it, in Table order."""
    rows = conn.execute(
        "SELECT DISTINCT a.* FROM rr_allocations AS a, json_each(a.footnote_ids_json) AS attached"
        " WHERE attached.value IN (SELECT value FROM json_each(?))"
        " ORDER BY a.freq_start_mhz, a.freq_end_mhz, a.region",
        (json.dumps(list(footnote_ids)),),
    )
    found: dict[str, list[Attachment]] = {footnote_id: [] for footnote_id in footnote_ids}
    for allocation in map(_allocation, rows):
        for service in allocation.services:
            for footnote_id in service["footnotes"]:
                if footnote_id in found:
                    found[footnote_id].append(Attachment(allocation, service["name"]))
        for footnote_id in allocation.band_footnotes:
            if footnote_id in found:
                found[footnote_id].append(Attachment(allocation, None))
    return found
