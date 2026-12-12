"""Tests for the RAG pipeline (offline, deterministic)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from models import DocumentChunk
from rag.document_processor import chunk_page, clean_text, process_pdf
from rag.embeddings import cosine, embed
from rag.retriever import RagRetriever
from rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
HANDBOOK = ROOT / "sample_documents" / "CMRIT_Information_Handbook_2024-25.pdf"


def make_chunk(chunk_id: str, doc: str, page: str, content: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=chunk_id, doc_name=doc, page=page, content=content)


def test_clean_text_removes_layout_noise() -> None:
    raw = "A . . . . .\nThe minimum attendance is 75%.\n\n\n\nHANDBOOK 2024-2025"
    cleaned = clean_text(raw)
    assert "minimum attendance is 75%" in cleaned
    # Lines made almost entirely of dots/padding are dropped.
    assert "A . . ." not in cleaned


def test_chunk_page_bounds_and_stability() -> None:
    text = " ".join(
        ["Students must maintain at least 75 percent attendance in every course."] * 25
    )
    chunks = chunk_page(text, doc_name="Handbook", page=12, chunk_size=300, overlap=60)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.content) <= 360
        assert chunk.page == "12"
        assert chunk.doc_name == "Handbook"
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    again = chunk_page(text, doc_name="Handbook", page=12, chunk_size=300, overlap=60)
    assert [chunk.id for chunk in chunks] == [chunk.id for chunk in again]


def test_embeddings_are_deterministic_and_normalised() -> None:
    first = embed("A minimum of 75% attendance is mandatory for all students.")
    second = embed("A minimum of 75% attendance is mandatory for all students.")
    assert first == second
    assert len(first) == 512
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
    assert cosine(first, second) > 0.99


def test_scanned_pdf_is_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scan.pdf"
    document = pymupdf.open()
    document.new_page()  # blank page, no text layer
    document.save(pdf_path)
    document.close()
    with pytest.raises(ValueError, match="scanned/image-only"):
        process_pdf(pdf_path)


def test_extract_handbook_contains_policy_text() -> None:
    assert HANDBOOK.exists(), "sample handbook missing from repository"
    chunks = process_pdf(HANDBOOK, doc_name="CMRIT Handbook", chunk_size=800)
    assert len(chunks) > 50
    joined = " ".join(chunk.content.lower() for chunk in chunks)
    assert "attendance" in joined
    assert "scholarship" in joined
    assert all(chunk.page.isdigit() for chunk in chunks)


def test_vector_store_add_query_and_persist(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    assert store.count() == 0
    chunks = [
        make_chunk(
            "a1", "CMRIT Handbook", "12",
            "A minimum of 75% attendance is mandatory for all students. "
            "Leaves may be requested from the class coordinator.",
        ),
        make_chunk(
            "a2", "Library Circular", "1",
            "The library is open from 8:00 AM to 9:00 PM on weekdays. "
            "Undergraduate students may borrow four books for fourteen days.",
        ),
        make_chunk(
            "a3", "Scholarship Circular", "2",
            "SC ST BC and EBC students may apply for scholarships by 31 October. "
            "The annual family income limit is 2.5 lakh rupees.",
        ),
    ]
    assert store.add_chunks(chunks) == 3
    assert store.count() == 3

    hits = store.query("minimum attendance requirement", n_results=2)
    assert hits
    assert hits[0][0].doc_name == "CMRIT Handbook"
    assert "75%" in hits[0][0].content

    # Persistence: a fresh instance pointing at the same directory sees data.
    reopened = VectorStore(tmp_path / "chroma")
    assert reopened.count() == 3
    summary = reopened.documents_summary()
    names = {row["doc_name"] for row in summary}
    assert {"CMRIT Handbook", "Library Circular", "Scholarship Circular"} <= names


def test_retriever_ranks_attendance_passage(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks(
        [
            make_chunk(
                "c1", "Handbook", "12",
                "A minimum of 75% attendance is mandatory. Students with attendance "
                "below 75% may be detained and cannot appear for end examinations.",
            ),
            make_chunk(
                "c2", "Library Circular", "1",
                "The central library remains open until 9 PM. Borrowed books must be "
                "returned within 14 days to avoid a late fee.",
            ),
            make_chunk(
                "c3", "Hostel Circular", "1",
                "Hostel residents must return before the 9:30 PM curfew. Leave forms "
                "must be submitted to the warden 24 hours in advance.",
            ),
        ]
    )
    retriever = RagRetriever(store, top_k=2)
    hits = retriever.retrieve("What attendance percentage is required?", domain_hint="attendance")
    assert hits
    assert hits[0].chunk.doc_name == "Handbook"
    assert "75%" in hits[0].chunk.content
    assert hits[0].score > 0


def test_retriever_empty_store_returns_empty(tmp_path: Path) -> None:
    retriever = RagRetriever(VectorStore(tmp_path / "chroma"))
    assert retriever.retrieve("attendance") == []


def test_document_deletion(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks(
        [
            make_chunk("d1", "Doc A", "1", "The library closes at 9 PM."),
            make_chunk("d2", "Doc B", "1", "The scholarship deadline is 31 October."),
        ]
    )
    store.delete_document("Doc A")
    assert store.count() == 1
    assert [row["doc_name"] for row in store.documents_summary()] == ["Doc B"]
