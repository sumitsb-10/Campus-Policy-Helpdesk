"""Tenant isolation for every chunk store and the identity helper."""

from __future__ import annotations

import pytest

from models import DocumentChunk
from rag.memory_store import MemoryVectorStore
from rag.vector_store import VectorStore


def make_chunk(chunk_id: str = "c1", doc_name: str = "Handbook", page: str = "1") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_name=doc_name,
        page=page,
        content="A minimum of 75% attendance is mandatory for all students.",
    )


# --------------------------------------------------------------------- memory
@pytest.mark.parametrize("store_class", [MemoryVectorStore])
def test_store_exposes_normalised_owner(store_class) -> None:
    store = store_class(owner="  Alice@Example.EDU ")
    assert store.owner == "alice@example.edu"


def test_memory_store_hides_other_owners_chunks() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk()])

    assert alice.count() == 1
    assert bob.count() == 0
    assert bob.query("attendance requirement") == []
    assert [chunk.doc_name for chunk, _ in alice.query("attendance requirement")] == [
        "Handbook"
    ]


def test_memory_store_identical_chunk_ids_do_not_collide() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk(chunk_id="same-id")])
    bob.add_chunks([make_chunk(chunk_id="same-id")])

    assert alice.count() == 1
    assert bob.count() == 1
    assert bob.all_chunks()[0].id == "same-id"


def test_memory_store_clear_is_scoped_to_owner() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk()])
    bob.add_chunks([make_chunk()])

    alice.clear()

    assert alice.count() == 0
    assert bob.count() == 1


def test_memory_store_delete_is_scoped_to_owner() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk(doc_name="Handbook")])
    bob.add_chunks([make_chunk(doc_name="Handbook")])

    bob.delete_document("Handbook")

    assert bob.count() == 0
    assert alice.count() == 1


def test_memory_store_documents_summary_is_scoped_to_owner() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk(doc_name="Alice Handbook")])
    bob.add_chunks([make_chunk(doc_name="Bob Circular")])

    assert [doc["doc_name"] for doc in alice.documents_summary()] == ["Alice Handbook"]
    assert [doc["doc_name"] for doc in bob.documents_summary()] == ["Bob Circular"]


def test_memory_store_domain_chunks_are_scoped_to_owner() -> None:
    alice = MemoryVectorStore(owner="alice@example.edu")
    bob = MemoryVectorStore(owner="bob@example.edu")
    alice.add_chunks([make_chunk(doc_name="Alice Handbook")])

    assert bob.domain_chunks("attendance") == []
    assert len(alice.domain_chunks("attendance")) == 1


# --------------------------------------------------------------------- chroma
@pytest.fixture()
def chroma_dir(tmp_path):
    return tmp_path / "chroma"


def test_chroma_store_hides_other_owners_chunks(chroma_dir) -> None:
    alice = VectorStore(chroma_dir, owner="alice@example.edu")
    bob = VectorStore(chroma_dir, owner="bob@example.edu")
    alice.add_chunks([make_chunk()])

    assert alice.count() == 1
    assert bob.count() == 0
    assert bob.query("attendance requirement") == []


def test_chroma_store_identical_chunk_ids_do_not_collide(chroma_dir) -> None:
    alice = VectorStore(chroma_dir, owner="alice@example.edu")
    bob = VectorStore(chroma_dir, owner="bob@example.edu")
    alice.add_chunks([make_chunk(chunk_id="same-id")])
    bob.add_chunks([make_chunk(chunk_id="same-id")])

    assert alice.count() == 1
    assert bob.count() == 1


def test_chroma_store_clear_is_scoped_to_owner(chroma_dir) -> None:
    alice = VectorStore(chroma_dir, owner="alice@example.edu")
    bob = VectorStore(chroma_dir, owner="bob@example.edu")
    alice.add_chunks([make_chunk()])
    bob.add_chunks([make_chunk()])

    alice.clear()

    assert alice.count() == 0
    assert bob.count() == 1


def test_chroma_store_delete_is_scoped_to_owner(chroma_dir) -> None:
    alice = VectorStore(chroma_dir, owner="alice@example.edu")
    bob = VectorStore(chroma_dir, owner="bob@example.edu")
    alice.add_chunks([make_chunk(doc_name="Handbook")])
    bob.add_chunks([make_chunk(doc_name="Handbook")])

    bob.delete_document("Handbook")

    assert bob.count() == 0
    assert alice.count() == 1


# ----------------------------------------------------------------------- auth
def test_resolve_owner_without_auth_configured_uses_demo_owner() -> None:
    from auth import resolve_owner

    assert resolve_owner(None, configured=False) == "demo"
    assert resolve_owner("someone@example.edu", configured=False) == "demo"


def test_resolve_owner_with_auth_configured_requires_a_login() -> None:
    from auth import resolve_owner

    assert resolve_owner(None, configured=True) is None
    assert resolve_owner("", configured=True) is None
    assert resolve_owner("alice@example.edu", configured=True) == "alice@example.edu"


def test_resolve_owner_normalises_email_case() -> None:
    from auth import resolve_owner

    assert resolve_owner("Alice@Example.EDU", configured=True) == "alice@example.edu"


def test_auth_configured_treats_a_missing_secrets_file_as_unconfigured() -> None:
    from auth import auth_configured

    class MissingSecrets:
        def __getitem__(self, key):  # noqa: D105
            raise FileNotFoundError("No secrets found")

    assert auth_configured(MissingSecrets()) is False
