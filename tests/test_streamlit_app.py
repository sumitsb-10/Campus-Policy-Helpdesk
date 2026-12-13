"""Tests for the hosted Streamlit deployment path.

The hosted app swaps ChromaDB for the in-memory store, so these tests prove that
the store contract and the full agent pipeline behave the same way there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.orchestrator import HelpdeskOrchestrator
from models import DocumentChunk
from rag.ingest import ingest_pdf
from rag.memory_store import MemoryVectorStore

ROOT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT_DIR / "sample_documents"


@pytest.fixture(scope="module")
def populated_store() -> MemoryVectorStore:
    store = MemoryVectorStore()
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        ingest_pdf(pdf, pdf.stem, store)
    return store


def test_memory_store_contract() -> None:
    store = MemoryVectorStore()
    chunks = [
        DocumentChunk(
            "a-1", "Library Policy", "1", "The central library opens at 8 am on weekdays."
        ),
        DocumentChunk(
            "a-2", "Library Policy", "2", "The late fee for an overdue book is Rs. 2 per day."
        ),
        DocumentChunk(
            "b-1", "Hostel Policy", "4", "Hostel leave requires written warden approval."
        ),
    ]
    assert store.add_chunks(chunks) == 3
    assert store.count() == 3

    hits = store.query("overdue book late fee", n_results=3)
    assert hits[0][0].id == "a-2"
    assert hits[0][1] >= hits[-1][1]
    assert all(0.0 <= score <= 1.0 for _, score in hits)

    scoped = store.query("leave approval", n_results=5, doc_name="Hostel Policy")
    assert [chunk.id for chunk, _ in scoped] == ["b-1"]

    summary = {row["doc_name"]: row for row in store.documents_summary()}
    assert summary["Library Policy"]["chunks"] == 2
    assert summary["Library Policy"]["pages"] == 2
    assert "library" in summary["Library Policy"]["domains"]

    store.delete_document("Library Policy")
    assert store.count() == 1
    assert [chunk.doc_name for chunk in store.all_chunks()] == ["Hostel Policy"]

    store.clear()
    assert store.count() == 0
    assert store.query("anything") == []


def test_memory_store_pipeline_matches_api_behaviour(
    populated_store: MemoryVectorStore,
) -> None:
    orchestrator = HelpdeskOrchestrator(populated_store)

    verified = orchestrator.answer(
        "When is the deadline to apply for the merit scholarship?"
    )
    assert verified.verdict == "verified"
    assert verified.needs_human_review is False
    assert verified.citations
    assert "15 November 2025" in verified.answer
    assert len(verified.trace) == 3

    conflict = orchestrator.answer(
        "What is the minimum attendance required for final-year students?"
    )
    assert conflict.verdict == "conflict"
    assert conflict.needs_human_review is True
    assert conflict.conflicts

    unanswerable = orchestrator.answer(
        "What is the penalty for late payment of hostel fees?"
    )
    assert unanswerable.verdict == "insufficient_evidence"
    assert unanswerable.needs_human_review is True
    assert unanswerable.citations == []


def test_reviewer_correction_demo(populated_store: MemoryVectorStore) -> None:
    from agents.reviewer_demo import run_reviewer_check

    payload = run_reviewer_check(HelpdeskOrchestrator(populated_store))
    assert payload["simulated"] is True
    result = payload["result"]
    assert result["verdict"] == "corrected"
    assert result["corrections"]
    assert "500" not in result["answer"]
    assert len(result["trace"]) == 3


def test_streamlit_app_labels_the_demo_tenant() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT_DIR / "streamlit_app.py"), default_timeout=180)
    app.run()
    assert not app.exception
    assert any("demo workspace" in block.value.lower() for block in app.caption)


def test_streamlit_app_renders_and_answers() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT_DIR / "streamlit_app.py"), default_timeout=180)
    app.run()
    assert not app.exception
    assert "Campus Policy Helpdesk" in [title.value for title in app.title]
    assert app.metric[0].value == "728"

    app.text_area[0].set_value(
        "When is the deadline to apply for the merit scholarship?"
    )
    app.button[0].click().run()
    assert not app.exception
    assert any("15 November 2025" in block.value for block in app.markdown)
    assert any(
        "Circular_Scholarship_Deadlines_2025" in expander.label
        for expander in app.expander
    )

    labels = [button.label for button in app.button]
    app.button[labels.index("Reviewer catches a hallucination")].click().run()
    assert not app.exception
    assert any("Seeded demonstration" in block.value for block in app.info)
    assert not any("Rs. 500" in block.value for block in app.markdown)
    assert any("Rs. 500" in block.value for block in app.warning)
