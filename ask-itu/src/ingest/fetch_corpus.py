"""Downloads the PDFs named in `corpus_manifest.yaml` into `data/pdfs/` (REQ-FN-305: reproducible build).

    uv run python -m ingest.fetch_corpus

* Radio Regulations: the zip is downloaded and Volume 1 is extracted to `rr/`.
* Recommendations: one PDF each, into `recs/`.
* A file whose SHA-256 already matches the manifest is not downloaded again.
* Every download is verified against the manifest before it is kept.
* Requests go only to https://www.itu.int, one per second, with a generic User-Agent.

The PDFs stay out of version control: the ITU posts them "free of charge for personal use".
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from .manifest import ITU_HOST, Manifest, ManifestError, load_manifest
from .paths import default_manifest_path, default_pdf_dir
from .standards import file_sha256

USER_AGENT = "corpus-fetch/1.0 (python-httpx)"
REQUEST_INTERVAL_S = 1.0
TIMEOUT_S = 60.0
MAX_REDIRECTS = 5
_CHUNK_BYTES = 1 << 16


class FetchError(RuntimeError):
    """A download failed, left the allowed host, or did not match the manifest hash."""


@dataclass(frozen=True)
class Download:
    what: str
    url: str
    path: Path
    sha256: str


@dataclass
class FetchSummary:
    downloaded: list[str]
    skipped: list[str]


def recommendation_downloads(manifest: Manifest, pdf_dir: Path) -> list[Download]:
    recs_dir = pdf_dir / "recs"
    return [Download(doc.doc_id, doc.pdf_url, recs_dir / doc.local_file, doc.sha256) for doc in manifest.documents]


def fetch_corpus(
    manifest: Manifest,
    pdf_dir: Path,
    client: httpx.Client,
    *,
    pause: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> FetchSummary:
    """Fetch every file that is missing or does not match its hash. Raises FetchError on the first failure."""
    summary = FetchSummary([], [])
    fetcher = _Fetcher(client, pause, log, summary)
    _fetch_radio_regulations(manifest, pdf_dir, fetcher)
    for download in recommendation_downloads(manifest, pdf_dir):
        fetcher.ensure(download)
    return summary


class _Fetcher:
    def __init__(
        self, client: httpx.Client, pause: Callable[[float], None], log: Callable[[str], None], summary: FetchSummary
    ) -> None:
        self._client = client
        self._pause = pause
        self._log = log
        self._summary = summary
        self._requests = 0

    def skip(self, what: str) -> None:
        self._summary.skipped.append(what)
        self._log(f"fetch: ok    {what} (already present)")

    def ensure(self, download: Download) -> None:
        if has_sha256(download.path, download.sha256):
            self.skip(download.what)
            return
        self._download(download)
        self._summary.downloaded.append(download.what)
        self._log(f"fetch: saved {download.what} -> {download.path.name}")

    def _download(self, download: Download) -> None:
        download.path.parent.mkdir(parents=True, exist_ok=True)
        partial = download.path.with_name(download.path.name + ".part")
        digest = hashlib.sha256()
        try:
            with open(partial, "wb") as handle:
                for chunk in self._stream(download.url):
                    digest.update(chunk)
                    handle.write(chunk)
            if digest.hexdigest() != download.sha256:
                raise FetchError(
                    f"{download.what}: the downloaded file does not match the SHA-256 in the manifest. "
                    "The ITU may have replaced the file: check the page and update the manifest."
                )
            os.replace(partial, download.path)
        finally:
            partial.unlink(missing_ok=True)

    def _stream(self, url: str) -> Iterator[bytes]:
        """Yield the body of `url`, following redirects by hand so each hop is checked against the host rule."""
        for _hop in range(MAX_REDIRECTS + 1):
            require_itu_url(url)
            if self._requests:
                self._pause(REQUEST_INTERVAL_S)
            self._requests += 1
            try:
                with self._client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("location", ""))
                        continue
                    if response.status_code != 200:
                        raise FetchError(f"HTTP {response.status_code} for {url}")
                    yield from response.iter_bytes(_CHUNK_BYTES)
                    return
            except httpx.HTTPError as exc:
                raise FetchError(f"request failed for {url}: {type(exc).__name__}") from exc
        raise FetchError(f"more than {MAX_REDIRECTS} redirects for {url}")


def _fetch_radio_regulations(manifest: Manifest, pdf_dir: Path, fetcher: _Fetcher) -> None:
    rr = manifest.radio_regulations
    pdf_path = pdf_dir / "rr" / rr.member_file
    if has_sha256(pdf_path, rr.pdf_sha256):
        fetcher.skip("Radio Regulations Volume 1")
        return
    zip_path = pdf_dir / "rr" / rr.zip_file
    fetcher.ensure(Download("Radio Regulations zip", rr.zip_url, zip_path, rr.zip_sha256))
    extract_member(zip_path, rr.member_file, pdf_path, rr.pdf_sha256)


def extract_member(zip_path: Path, member: str, destination: Path, sha256: str) -> None:
    """Copy one named member out of the zip. Nothing else is extracted, so member paths cannot escape."""
    partial = destination.with_name(destination.name + ".part")
    try:
        with zipfile.ZipFile(zip_path) as archive, archive.open(member) as source, open(partial, "wb") as target:
            for chunk in iter(lambda: source.read(_CHUNK_BYTES), b""):
                target.write(chunk)
        if file_sha256(partial) != sha256:
            raise FetchError(f"{member} inside {zip_path.name} does not match the SHA-256 in the manifest.")
        os.replace(partial, destination)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise FetchError(f"{zip_path.name} does not contain a readable '{member}'.") from exc
    finally:
        partial.unlink(missing_ok=True)


def has_sha256(path: Path, sha256: str) -> bool:
    return path.is_file() and file_sha256(path) == sha256


def require_itu_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != ITU_HOST:
        raise FetchError(f"refusing to fetch from outside https://{ITU_HOST}/: {parts.scheme}://{parts.hostname}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ingest.fetch_corpus",
        description=f"Download the PDFs named in the manifest from https://{ITU_HOST}/ and verify their SHA-256.",
    )
    parser.add_argument("--manifest", type=Path, default=default_manifest_path(), help="corpus manifest (YAML)")
    parser.add_argument("--pdf-dir", type=Path, default=default_pdf_dir(), help="target folder (rr/ and recs/)")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S, follow_redirects=False) as client:
            summary = fetch_corpus(manifest, args.pdf_dir, client)
    except (ManifestError, FetchError) as exc:
        print(f"fetch: error: {exc}", file=sys.stderr)
        return 1
    print(f"fetch: {len(summary.downloaded)} downloaded, {len(summary.skipped)} already present, in {args.pdf_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
