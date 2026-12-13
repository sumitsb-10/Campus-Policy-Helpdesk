"""PDF ingestion helpers shared by the API and the Streamlit app."""

from __future__ import annotations

import re
from pathlib import Path

from config import settings
from rag.document_processor import detect_domains, process_pdf


def sanitize_doc_name(filename: str) -> str:
    """Keep a readable, path-safe document name derived from the filename."""
    stem = Path(filename or "").stem
    stem = re.sub(r"[^A-Za-z0-9 _\-().]+", "", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return (stem[:120] or "Untitled document")


def ingest_pdf(path: Path | bytes, doc_name: str, store) -> dict:
    """Extract, chunk, and index one PDF; replaces an existing document of the same name."""
    chunks = process_pdf(
        path,
        doc_name=doc_name,
        chunk_size=settings.CHUNK_SIZE,
        overlap=settings.CHUNK_OVERLAP,
    )
    store.delete_document(doc_name)
    store.add_chunks(chunks)
    pages = sorted({int(chunk.page) for chunk in chunks if chunk.page.isdigit()})
    domains: set[str] = set()
    for chunk in chunks:
        domains.update(detect_domains(chunk.content))
    return {
        "doc_name": doc_name,
        "chunks": len(chunks),
        "pages": len(pages),
        "domains": sorted(domains),
    }
