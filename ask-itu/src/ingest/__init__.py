"""Offline corpus ingestion for the One-ITU Intelligence Gateway (REQ-SW-005, REQ-FN-305, SAD VC-03.3).

Nothing in this package runs at request time. `ingest.fetch_corpus` downloads the PDFs named in
`corpus_manifest.yaml`; `ingest.ingest` parses them and builds `data/corpus.db`.
"""

# Written to corpus_meta.ingest_version. Raise it when a parser change alters the extracted rows.
INGEST_VERSION = "1.0.0"
