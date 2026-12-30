"""Tests for `ingest.fetch_corpus`: hash checks, skipping, host rule, pacing (REQ-FN-305).

Default tests use httpx.MockTransport. The one test that contacts www.itu.int is marked `live`.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ingest.fetch_corpus import (
    REQUEST_INTERVAL_S,
    USER_AGENT,
    Download,
    FetchError,
    extract_member,
    fetch_corpus,
    recommendation_downloads,
    require_itu_url,
)
from ingest.manifest import Manifest, load_manifest

PDF_3102 = b"%PDF-1.6 Y.3102 body"
PDF_3150 = b"%PDF-1.6 Y.3150 body"
PDF_RR = b"%PDF-1.6 Radio Regulations Volume 1"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rr_zip(member: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, data)
        archive.writestr("other volume.pdf", b"not extracted")
    return buffer.getvalue()


@pytest.fixture
def manifest(fixtures_dir: Path) -> Manifest:
    """The cut-down manifest with hashes that match the fake files served below."""
    base = load_manifest(fixtures_dir / "ingest" / "mini_manifest.yaml")
    zip_bytes = rr_zip(base.radio_regulations.member_file, PDF_RR)
    rr = replace(base.radio_regulations, zip_sha256=sha(zip_bytes), pdf_sha256=sha(PDF_RR))
    y3102, y3150 = base.documents
    return replace(base, radio_regulations=rr, documents=(replace(y3102, sha256=sha(PDF_3102)), replace(y3150, sha256=sha(PDF_3150))))


class Site:
    """A fake www.itu.int that records the requests it receives."""

    def __init__(self, manifest: Manifest) -> None:
        y3102, y3150 = manifest.documents
        self.bodies = {
            manifest.radio_regulations.zip_url: rr_zip(manifest.radio_regulations.member_file, PDF_RR),
            y3102.pdf_url: PDF_3102,
            y3150.pdf_url: PDF_3150,
        }
        self.redirects: dict[str, str] = {}
        self.requests: list[httpx.Request] = []
        self.pauses: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url in self.redirects:
            return httpx.Response(302, headers={"location": self.redirects[url]})
        if url in self.bodies:
            return httpx.Response(200, content=self.bodies[url])
        return httpx.Response(404)

    def fetch(self, manifest: Manifest, pdf_dir: Path):
        with httpx.Client(transport=httpx.MockTransport(self.handle), headers={"User-Agent": USER_AGENT}) as client:
            return fetch_corpus(manifest, pdf_dir, client, pause=self.pauses.append, log=lambda _line: None)


def test_downloads_verifies_and_extracts_volume_1(manifest: Manifest, tmp_path: Path) -> None:
    site = Site(manifest)
    summary = site.fetch(manifest, tmp_path)
    assert summary.downloaded == ["Radio Regulations zip", "ITU-T Y.3102", "ITU-T Y.3150"] and summary.skipped == []
    assert (tmp_path / "rr" / "rr-vol-1.pdf").read_bytes() == PDF_RR
    assert not (tmp_path / "rr" / "other volume.pdf").exists()  # only the named member is extracted
    assert (tmp_path / "recs" / "T-REC-Y.3102-201805-I.pdf").read_bytes() == PDF_3102
    assert not list(tmp_path.rglob("*.part"))
    assert all(r.url.host == "www.itu.int" and r.headers["user-agent"] == USER_AGENT for r in site.requests)
    assert site.pauses == [REQUEST_INTERVAL_S, REQUEST_INTERVAL_S]  # one pause between consecutive requests


def test_files_with_a_matching_hash_are_not_downloaded_again(manifest: Manifest, tmp_path: Path) -> None:
    Site(manifest).fetch(manifest, tmp_path)
    second = Site(manifest)
    summary = second.fetch(manifest, tmp_path)
    assert second.requests == [] and summary.downloaded == []
    assert summary.skipped == ["Radio Regulations Volume 1", "ITU-T Y.3102", "ITU-T Y.3150"]


def test_a_stale_file_is_replaced(manifest: Manifest, tmp_path: Path) -> None:
    Site(manifest).fetch(manifest, tmp_path)
    stale = tmp_path / "recs" / "T-REC-Y.3150-202009-I.pdf"
    stale.write_bytes(b"an older edition")
    site = Site(manifest)
    assert site.fetch(manifest, tmp_path).downloaded == ["ITU-T Y.3150"]
    assert stale.read_bytes() == PDF_3150 and len(site.requests) == 1


def test_hash_mismatch_is_an_error_and_nothing_is_kept(manifest: Manifest, tmp_path: Path) -> None:
    site = Site(manifest)
    site.bodies[manifest.documents[0].pdf_url] = b"<html>login page</html>"
    with pytest.raises(FetchError, match="ITU-T Y.3102: the downloaded file does not match"):
        site.fetch(manifest, tmp_path)
    assert not list((tmp_path / "recs").iterdir())


def test_http_error_is_reported_without_the_response_body(manifest: Manifest, tmp_path: Path) -> None:
    site = Site(manifest)
    del site.bodies[manifest.documents[1].pdf_url]
    with pytest.raises(FetchError, match="HTTP 404"):
        site.fetch(manifest, tmp_path)


def test_redirect_inside_the_host_is_followed(manifest: Manifest, tmp_path: Path) -> None:
    site = Site(manifest)
    url = manifest.documents[0].pdf_url
    moved = "https://www.itu.int/rec/dologin_pub.asp?moved=1"
    site.bodies[moved] = site.bodies.pop(url)
    site.redirects[url] = "/rec/dologin_pub.asp?moved=1"
    assert "ITU-T Y.3102" in site.fetch(manifest, tmp_path).downloaded


def test_redirect_to_another_host_is_refused(manifest: Manifest, tmp_path: Path) -> None:
    site = Site(manifest)
    site.redirects[manifest.documents[0].pdf_url] = "https://mirror.example.org/y3102.pdf"
    with pytest.raises(FetchError, match="refusing to fetch from outside"):
        site.fetch(manifest, tmp_path)
    assert all(r.url.host == "www.itu.int" for r in site.requests)


@pytest.mark.parametrize("url", ["http://www.itu.int/rec/x.pdf", "https://itu.int.example.org/x.pdf", "file:///etc/passwd"])
def test_only_https_www_itu_int_is_allowed(url: str) -> None:
    with pytest.raises(FetchError):
        require_itu_url(url)


def test_zip_without_the_member_or_with_other_content_is_an_error(tmp_path: Path) -> None:
    archive = tmp_path / "rr.zip"
    archive.write_bytes(rr_zip("rr-vol-1.pdf", PDF_RR))
    with pytest.raises(FetchError, match="does not contain"):
        extract_member(archive, "absent.pdf", tmp_path / "out.pdf", sha(PDF_RR))
    with pytest.raises(FetchError, match="does not match the SHA-256"):
        extract_member(archive, "rr-vol-1.pdf", tmp_path / "out.pdf", "0" * 64)
    assert not (tmp_path / "out.pdf").exists() and not (tmp_path / "out.pdf.part").exists()


def test_project_manifest_names_one_download_per_document(project_root: Path, tmp_path: Path) -> None:
    project = load_manifest(project_root / "corpus_manifest.yaml")
    downloads = recommendation_downloads(project, tmp_path)
    assert len(downloads) == 20 and len({d.path for d in downloads}) == 20
    assert all(isinstance(d, Download) and d.url.startswith("https://www.itu.int/") for d in downloads)
    assert all(d.path.parent == tmp_path / "recs" and d.path.suffix == ".pdf" for d in downloads)


@pytest.mark.live
def test_live_download_of_one_recommendation_matches_the_manifest(
    project_root: Path, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Fetches ITU-T Y.3110 (350 KB) from www.itu.int and checks it against the manifest hash."""
    # The project's pytest options do not deselect `live` by themselves, so the test guards itself.
    if "live" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("network test: run with -m live")
    project = load_manifest(project_root / "corpus_manifest.yaml")
    y3110 = next(d for d in project.documents if d.doc_id == "ITU-T Y.3110")
    only = replace(project, documents=(y3110,))
    rr_dir = tmp_path / "rr"
    rr_dir.mkdir()
    local_rr = project_root / "data" / "pdfs" / "rr" / project.radio_regulations.member_file
    if not local_rr.is_file():
        pytest.skip("the 70 MB Radio Regulations zip is not downloaded by this test; run fetch_corpus first")
    (rr_dir / project.radio_regulations.member_file).write_bytes(local_rr.read_bytes())
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60.0) as client:
        summary = fetch_corpus(only, tmp_path, client, log=lambda _line: None)
    assert summary.downloaded == ["ITU-T Y.3110"]
    assert hashlib.sha256((tmp_path / "recs" / y3110.local_file).read_bytes()).hexdigest() == y3110.sha256
