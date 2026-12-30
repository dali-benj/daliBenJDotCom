"""Loader and validator for `corpus_manifest.yaml` (SRS 7.3, SAD VC-03.3 step 1).

The manifest is the single source of truth for what the corpus contains and for publication
statuses. This module turns it into immutable dataclasses and rejects a manifest that the
build could not store without breaking a constraint of CORPUS_SCHEMA (REQ-DB-003).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

ITU_HOST = "www.itu.int"
SECTORS = frozenset({"ITU-R", "ITU-T", "ITU-D", "External"})
NODE_KINDS = frozenset({"recommendation", "report", "external"})
NODE_STATUSES = frozenset({"In Force", "Superseded", "Withdrawn", "External"})
# Edition statuses as the ITU pages print them. Only the first three can be stored
# (standards_editions.status CHECK); "In Force (prepublished)" is stored as "In Force".
EDITION_STATUSES = frozenset({"In Force", "Superseded", "Withdrawn", "In Force (prepublished)", "Pre-published"})
_STORED_EDITION_STATUS = {
    "In Force": "In Force",
    "In Force (prepublished)": "In Force",
    "Superseded": "Superseded",
    "Withdrawn": "Withdrawn",
}


class ManifestError(ValueError):
    """The manifest is missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class Edition:
    label: str  # as printed on the ITU page, e.g. "M.2150-2 (12/2023)"
    date: str | None  # "YYYY-MM", or "YYYY" when the page gives no month
    status: str
    cite_as: str | None  # how a citation names it: "2017", "2017 Cor.1", "M.2150-2"
    component: str | None  # "Cor1", "Amd2", "ImplementersGuide" ...; None for a full edition
    edition_id: str | None  # ITU identifier, e.g. "T-REC-Y.3150-201801-S"
    title: str | None  # only when it differs from the document title

    @property
    def stored_status(self) -> str | None:
        """Status as stored in standards_editions, or None when the edition is not stored."""
        return _STORED_EDITION_STATUS.get(self.status) if self.cite_as else None

    @property
    def is_base(self) -> bool:
        return self.component is None


@dataclass(frozen=True)
class Document:
    doc_id: str
    sector: str
    node_kind: str
    title: str
    status: str
    in_force_edition: str | None
    edition_date: str | None
    source_url: str | None
    pdf_url: str | None
    local_file: str | None
    sha256: str | None
    aliases: tuple[str, ...]
    editions: tuple[Edition, ...]

    @property
    def ingested(self) -> bool:
        return self.local_file is not None

    @property
    def stored_editions(self) -> tuple[Edition, ...]:
        return tuple(e for e in self.editions if e.stored_status)

    def edition_url(self, edition: Edition) -> str | None:
        if edition.edition_id and self.node_kind == "recommendation":
            return f"https://{ITU_HOST}/rec/{edition.edition_id}"
        return self.source_url


@dataclass(frozen=True)
class RadioRegulations:
    edition: str
    title: str
    landing_url: str
    zip_url: str
    zip_file: str
    zip_sha256: str
    member_file: str
    pdf_sha256: str
    slice_start_mhz: float
    slice_end_mhz: float


@dataclass(frozen=True)
class Manifest:
    status_checked_utc: str
    radio_regulations: RadioRegulations
    documents: tuple[Document, ...]
    reference_only: tuple[Document, ...]
    sha256: str  # of the manifest file bytes

    @property
    def all_documents(self) -> tuple[Document, ...]:
        return self.documents + self.reference_only

    def alias_index(self) -> dict[str, str]:
        """Every key a document can be cited under (doc_id and aliases) -> doc_id."""
        index: dict[str, str] = {}
        for doc in self.all_documents:
            index[doc.doc_id] = doc.doc_id
            for alias in doc.aliases:
                index[alias] = doc.doc_id
        return index


def load_manifest(path: Path) -> Manifest:
    try:
        raw_bytes = Path(path).read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc.strerror}") from exc
    try:
        raw = yaml.safe_load(raw_bytes)
    except yaml.YAMLError as exc:
        raise ManifestError(f"manifest {path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError("manifest must be a YAML mapping")
    manifest = Manifest(
        status_checked_utc=_text(raw, "status_checked_utc", "manifest"),
        radio_regulations=_radio_regulations(_mapping(raw, "radio_regulations")),
        documents=tuple(_document(d, ingested=True) for d in _sequence(raw, "documents")),
        reference_only=tuple(_document(d, ingested=False) for d in _sequence(raw, "reference_only")),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
    _check_unique_keys(manifest)
    return manifest


# ---------------------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------------------


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ManifestError(f"manifest section '{key}' is missing or not a mapping")
    return value


def _sequence(raw: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ManifestError(f"manifest section '{key}' is missing or not a list of mappings")
    return value


def _text(raw: dict[str, Any], key: str, where: str) -> str:
    value = raw.get(key)
    if value is None or str(value).strip() == "":
        raise ManifestError(f"{where}: required field '{key}' is missing")
    return str(value).strip()


def _optional(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    return None if value is None or str(value).strip() == "" else str(value).strip()


def _one_of(value: str, allowed: frozenset[str], field: str, where: str) -> str:
    if value not in allowed:
        raise ManifestError(f"{where}: {field} '{value}' is not one of {sorted(allowed)}")
    return value


def _itu_url(url: str, field: str, where: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != ITU_HOST:
        raise ManifestError(f"{where}: {field} must be an https://{ITU_HOST}/ URL")
    return url


def _sha256(value: str, field: str, where: str) -> str:
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ManifestError(f"{where}: {field} must be 64 lower-case hex digits")
    return value


def _radio_regulations(raw: dict[str, Any]) -> RadioRegulations:
    where = "radio_regulations"
    band = _mapping(raw, "slice")
    try:
        start, end = float(band["start_mhz"]), float(band["end_mhz"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ManifestError(f"{where}: slice needs numeric start_mhz and end_mhz") from exc
    if end <= start:
        raise ManifestError(f"{where}: slice end_mhz must be greater than start_mhz")
    return RadioRegulations(
        edition=_text(raw, "edition", where),
        title=_text(raw, "title", where),
        landing_url=_itu_url(_text(raw, "landing_url", where), "landing_url", where),
        zip_url=_itu_url(_text(raw, "zip_url", where), "zip_url", where),
        zip_file=_text(raw, "zip_file", where),
        zip_sha256=_sha256(_text(raw, "zip_sha256", where), "zip_sha256", where),
        member_file=_text(raw, "member_file", where),
        pdf_sha256=_sha256(_text(raw, "pdf_sha256", where), "pdf_sha256", where),
        slice_start_mhz=start,
        slice_end_mhz=end,
    )


def _edition(raw: dict[str, Any], where: str) -> Edition:
    return Edition(
        label=_text(raw, "label", where),
        date=_optional(raw, "date"),
        status=_one_of(_text(raw, "status", where), EDITION_STATUSES, "edition status", where),
        cite_as=_optional(raw, "cite_as"),
        component=_optional(raw, "component"),
        edition_id=_optional(raw, "edition_id"),
        title=_optional(raw, "title"),
    )


def _document(raw: dict[str, Any], *, ingested: bool) -> Document:
    doc_id = _text(raw, "doc_id", "document")
    where = f"document '{doc_id}'"
    editions = tuple(_edition(e, where) for e in raw.get("editions") or [])
    labels = [e.cite_as for e in editions if e.cite_as]
    if len(labels) != len(set(labels)):
        raise ManifestError(f"{where}: two editions share the same cite_as")
    pdf_url = local_file = sha256 = None
    if ingested:
        pdf_url = _itu_url(_text(raw, "pdf_url", where), "pdf_url", where)
        local_file = _text(raw, "local_file", where)
        if Path(local_file).name != local_file:
            raise ManifestError(f"{where}: local_file must be a bare file name")
        sha256 = _sha256(_text(raw, "sha256", where), "sha256", where)
    return Document(
        doc_id=doc_id,
        sector=_one_of(_text(raw, "sector", where), SECTORS, "sector", where),
        node_kind=_one_of(_text(raw, "node_kind", where), NODE_KINDS, "node_kind", where),
        title=_text(raw, "title", where),
        status=_one_of(_text(raw, "status", where), NODE_STATUSES, "status", where),
        in_force_edition=_optional(raw, "in_force_edition"),
        edition_date=_optional(raw, "edition_date"),
        source_url=_optional(raw, "source_url"),
        pdf_url=pdf_url,
        local_file=local_file,
        sha256=sha256,
        aliases=tuple(str(a) for a in raw.get("aliases") or []),
        editions=editions,
    )


def _check_unique_keys(manifest: Manifest) -> None:
    seen: dict[str, str] = {}
    for doc in manifest.all_documents:
        for key in (doc.doc_id, *doc.aliases):
            if key in seen:
                raise ManifestError(f"key '{key}' is used by both '{seen[key]}' and '{doc.doc_id}'")
            seen[key] = doc.doc_id
