"""Offline ingestion CLI: builds `data/corpus.db` from the PDFs named in `corpus_manifest.yaml`.

Implements REQ-SW-005 and REQ-FN-305 with the procedure of SAD VC-03.3:
1. load the manifest;
2. parse the Radio Regulations slice and the Recommendation PDFs (PyMuPDF, regular expressions);
3. write `corpus.build.db` with foreign keys on, verify it, then replace `corpus.db` atomically
   and write the build report. A failed check leaves the old `corpus.db` untouched.

Usage:
    uv run python -m ingest.ingest              build
    uv run python -m ingest.ingest --check      verify the existing corpus.db against the manifest
    uv run python -m ingest.ingest --rr-only    parse the Radio Regulations only and print the result
    uv run python -m ingest.ingest --recs-only  parse the Recommendations only and print the result

The CLI never opens a network connection; `python -m ingest.fetch_corpus` downloads the PDFs.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from one_itu_common.db import corpus_uri, create_corpus_build_db

from .corpus_store import write_corpus
from .manifest import Manifest, ManifestError, load_manifest
from .paths import default_corpus_path, default_manifest_path, default_pdf_dir
from .report import build_report, write_report
from .rr_parser import RrExtraction, parse_radio_regulations
from .standards import IngestError, StandardsData, build_standards, parse_recommendations, require_file
from .verify import Check, failures, verify_against_manifest, verify_corpus

BUILD_DB_NAME = "corpus.build.db"
REPORT_STEM = "corpus_build_report"
EXIT_OK, EXIT_INPUT_ERROR, EXIT_CHECK_FAILED = 0, 1, 2


@dataclass(frozen=True)
class BuildResult:
    content_sha256: str
    checks: list[Check]
    report: dict[str, Any]

    @property
    def ok(self) -> bool:
        return not failures(self.checks)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.check:
            return _check(manifest, args.out)
        if args.rr_only or args.recs_only:
            return _dry_run(manifest, args.pdf_dir, rr_only=args.rr_only)
        result = build_corpus(manifest, args.pdf_dir, args.out)
    except (ManifestError, IngestError) as exc:
        print(f"ingest: error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    _print_checks(result.checks)
    if not result.ok:
        print(
            f"ingest: verification failed. {args.out.name} was not replaced; "
            f"the rejected build is {args.out.with_name(BUILD_DB_NAME)}.",
            file=sys.stderr,
        )
        return EXIT_CHECK_FAILED
    counts = result.report["counts"]
    print(
        f"ingest: wrote {args.out} in {result.report['build_seconds']} s: "
        + ", ".join(f"{value} {name}" for name, value in counts.items())
    )
    print(f"ingest: content_sha256 {result.content_sha256}")
    print(f"ingest: report {args.out.with_name(REPORT_STEM + '.md')}")
    return EXIT_OK


def build_corpus(manifest: Manifest, pdf_dir: Path, out: Path) -> BuildResult:
    """Parse, write `corpus.build.db`, verify, and on success replace `out` and write the report."""
    started = time.monotonic()
    rr = _parse_rr(manifest, pdf_dir)
    standards = build_standards(manifest, parse_recommendations(manifest, pdf_dir / "recs"))
    out.parent.mkdir(parents=True, exist_ok=True)
    build_path = out.with_name(BUILD_DB_NAME)
    _remove_build_files(build_path)
    conn = create_corpus_build_db(build_path)
    try:
        built_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        content_hash = write_corpus(conn, manifest, rr, standards, built_utc)
        checks = verify_corpus(conn)
        report = build_report(conn, manifest, rr, standards, checks, time.monotonic() - started)
    finally:
        conn.close()
    result = BuildResult(content_hash, checks, report)
    if result.ok:
        os.replace(build_path, out)  # atomic on one filesystem: readers see the old file or the new one
        write_report(report, out.with_name(f"{REPORT_STEM}.json"), out.with_name(f"{REPORT_STEM}.md"))
    return result


def _parse_rr(manifest: Manifest, pdf_dir: Path) -> RrExtraction:
    rr = manifest.radio_regulations
    path = pdf_dir / "rr" / rr.member_file
    require_file(path, rr.pdf_sha256, "Radio Regulations Volume 1 PDF")
    return parse_radio_regulations(path, rr.slice_start_mhz, rr.slice_end_mhz)


def _remove_build_files(build_path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        build_path.with_name(build_path.name + suffix).unlink(missing_ok=True)


def _check(manifest: Manifest, corpus_path: Path) -> int:
    """Verify an existing corpus.db without rebuilding it. The file is opened read-only."""
    if not corpus_path.is_file():
        raise IngestError(f"{corpus_path} does not exist. Build it with `python -m ingest.ingest`.")
    conn = sqlite3.connect(corpus_uri(corpus_path), uri=True)
    try:
        checks = verify_corpus(conn) + verify_against_manifest(conn, manifest)
    except sqlite3.DatabaseError as exc:
        raise IngestError(f"{corpus_path.name} is not a readable corpus database ({exc}).") from exc
    finally:
        conn.close()
    _print_checks(checks)
    return EXIT_CHECK_FAILED if failures(checks) else EXIT_OK


def _dry_run(manifest: Manifest, pdf_dir: Path, *, rr_only: bool) -> int:
    """Parse one half of the corpus and print what was found. Nothing is written."""
    if rr_only:
        rr = _parse_rr(manifest, pdf_dir)
        print(f"ingest: {len(rr.rows)} allocation rows, {len(rr.footnotes)} footnotes, {len(rr.problems)} problems")
        for row in rr.rows:
            print(f"  Region {row.region}  {row.band_label}  {row.source_page}  {' '.join(row.footnote_ids)}")
        _print_flags({"Radio Regulations": rr.problems})
    else:
        standards = build_standards(manifest, parse_recommendations(manifest, pdf_dir / "recs"))
        _print_standards(standards)
    print("ingest: dry run, corpus.db was not written")
    return EXIT_OK


def _print_standards(standards: StandardsData) -> None:
    by_type = Counter(edge.ref_type for edge in standards.edges)
    print(
        f"ingest: {len(standards.nodes)} nodes, {len(standards.editions)} editions, {len(standards.edges)} edges "
        f"({by_type['Normative']} normative, {by_type['Informative']} informative), "
        f"{len(standards.definitions)} definitions, {len(standards.unknown_targets)} targets absent from the manifest"
    )
    _print_flags(standards.flags)


def _print_flags(flags: dict[str, list[str]]) -> None:
    for name, items in flags.items():
        for item in items:
            print(f"  flag: {name}: {item}")


def _print_checks(checks: list[Check]) -> None:
    for check in checks:
        print(f"ingest: {'pass' if check.ok else 'FAIL'}  {check.name}: {check.detail}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="one-itu-ingest",
        description="Build data/corpus.db from the PDFs named in corpus_manifest.yaml. Never uses the network.",
    )
    parser.add_argument("--manifest", type=Path, default=default_manifest_path(), help="corpus manifest (YAML)")
    parser.add_argument(
        "--pdf-dir", type=Path, default=default_pdf_dir(), help="folder with rr/ and recs/ (see ingest.fetch_corpus)"
    )
    parser.add_argument(
        "--out", type=Path, default=default_corpus_path(), help="corpus database to write, or to verify with --check"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the existing corpus database against the manifest")
    mode.add_argument("--rr-only", action="store_true", help="parse the Radio Regulations only; print, write nothing")
    mode.add_argument("--recs-only", action="store_true", help="parse the Recommendations only; print, write nothing")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
