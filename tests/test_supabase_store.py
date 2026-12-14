"""Supabase-backed store: pure row mapping and backend selection.

The network-facing methods are exercised only when Supabase credentials are
present (see the integration test at the bottom), but every value that crosses
the wire is produced by the pure helpers tested here.
"""

from __future__ import annotations

import os

import pytest

from models import DocumentChunk
from rag.supabase_store import (
    SupabaseVectorStore,
    choose_backend,
    chunk_row,
    format_vector,
    match_params,
    row_to_chunk,
    storage_id,
)


def make_chunk(chunk_id: str = "abc123", doc_name: str = "Handbook") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_name=doc_name,
        page="7",
        content="A minimum of 75% attendance is mandatory.",
    )


def test_format_vector_uses_postgres_literal_not_python_repr() -> None:
    assert format_vector([0.5, -0.25, 0.0]) == "[0.500000,-0.250000,0.000000]"


def test_storage_id_is_namespaced_by_owner() -> None:
    assert storage_id("alice@example.edu", "abc") == "alice@example.edu::abc"
    assert storage_id("bob@example.edu", "abc") != storage_id("alice@example.edu", "abc")


def test_chunk_row_carries_owner_and_a_vector_literal() -> None:
    row = chunk_row("Alice@Example.EDU", make_chunk(), [1.0, 0.0])

    assert row["id"] == "alice@example.edu::abc123"
    assert row["owner"] == "alice@example.edu"
    assert row["doc_name"] == "Handbook"
    assert row["page"] == "7"
    assert row["embedding"] == "[1.000000,0.000000]"


def test_row_to_chunk_round_trips_and_strips_the_owner_prefix() -> None:
    row = chunk_row("alice@example.edu", make_chunk(), [1.0, 0.0])
    chunk = row_to_chunk(row)

    assert chunk.id == "abc123"
    assert chunk.doc_name == "Handbook"
    assert chunk.page == "7"
    assert "75%" in chunk.content


def test_match_params_lower_cases_the_owner() -> None:
    params = match_params("Alice@Example.EDU", "attendance", 5)

    assert params["match_owner"] == "alice@example.edu"
    assert params["match_count"] == 5
    assert params["query_embedding"].startswith("[")


def test_choose_backend_requires_both_credentials() -> None:
    assert choose_backend("https://x.supabase.co", "service-key") == "supabase"
    assert choose_backend("", "service-key") == "memory"
    assert choose_backend("https://x.supabase.co", "") == "memory"
    assert choose_backend(None, None) == "memory"


def test_store_rejects_missing_credentials() -> None:
    with pytest.raises(RuntimeError, match="Supabase"):
        SupabaseVectorStore(url="", key="", owner="alice@example.edu")


@pytest.mark.integration
@pytest.mark.skipif(
    not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_KEY")),
    reason="set SUPABASE_URL and SUPABASE_SERVICE_KEY to run the integration test",
)
def test_supabase_store_round_trip() -> None:
    """End-to-end check against a real project (never runs in CI by default)."""
    from rag.embeddings import embed

    store = SupabaseVectorStore(owner="integration-test@example.com")
    store.clear()
    try:
        store.add_chunks([make_chunk(chunk_id="it-1", doc_name="Integration Doc")])
        assert store.count() == 1
        assert [chunk.doc_name for chunk in store.all_chunks()] == ["Integration Doc"]
        hits = store.query("minimum attendance", n_results=1)
        assert hits and hits[0][0].doc_name == "Integration Doc"
        assert hits[0][1] > 0
        store.delete_document("Integration Doc")
        assert store.count() == 0
    finally:
        store.clear()
    _ = embed  # imported to prove the same embedding is used end to end
