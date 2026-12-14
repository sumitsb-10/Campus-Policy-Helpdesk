"""Supabase (Postgres + pgvector) chunk store for the hosted deployment.

The Streamlit process is stateless and its disk is ephemeral, so uploads must
live in a database. This backend stores chunks and their embeddings in Supabase
and does similarity search through the ``match_chunks`` SQL function shipped in
``supabase/schema.sql``.

Isolation is enforced by ``owner`` on every row and every query. The app talks to
Postgres with the service-role key from Streamlit secrets, so the key never
reaches the browser.
"""

from __future__ import annotations

from collections.abc import Iterable

from models import DocumentChunk
from rag.document_processor import detect_domains
from rag.embeddings import embed
from rag.store_base import BaseChunkStore, normalise_owner

TABLE = "chunks"
_BATCH_SIZE = 100
_VECTOR_PRECISION = 6


# ----------------------------------------------------------------- pure helpers
def format_vector(vector: Iterable[float]) -> str:
    """Serialise an embedding as a pgvector literal, not a Python list repr."""
    return "[" + ",".join(f"{float(value):.{_VECTOR_PRECISION}f}" for value in vector) + "]"


def storage_id(owner: str, chunk_id: str) -> str:
    """Namespace a chunk id by tenant so identical uploads cannot collide."""
    return f"{normalise_owner(owner)}::{chunk_id}"


def chunk_row(owner: str, chunk: DocumentChunk, vector: Iterable[float]) -> dict:
    """One ``chunks`` row for upsert."""
    return {
        "id": storage_id(owner, chunk.id),
        "owner": normalise_owner(owner),
        "doc_name": chunk.doc_name,
        "page": chunk.page,
        "content": chunk.content,
        "embedding": format_vector(vector),
    }


def row_to_chunk(row: dict) -> DocumentChunk:
    """Rebuild a chunk from a database row, stripping the owner prefix."""
    raw_id = str(row.get("id", ""))
    chunk_id = raw_id.split("::", 1)[-1] if "::" in raw_id else raw_id
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_name=str(row.get("doc_name", "unknown")),
        page=str(row.get("page", "")),
        content=str(row.get("content", "")),
    )


def match_params(owner: str, query_text: str, count: int) -> dict:
    """Arguments for the ``match_chunks`` RPC."""
    return {
        "query_embedding": format_vector(embed(query_text)),
        "match_owner": normalise_owner(owner),
        "match_count": max(1, int(count)),
    }


def choose_backend(url: str | None, key: str | None) -> str:
    """Pick the store backend from configuration."""
    return "supabase" if url and key else "memory"


# ----------------------------------------------------------------------- store
class SupabaseVectorStore(BaseChunkStore):
    """Persistent, per-tenant chunk store backed by Supabase Postgres."""

    def __init__(
        self,
        url: str | None = None,
        key: str | None = None,
        owner: str = "default",
        client: object | None = None,
    ) -> None:
        super().__init__(owner=owner)
        if client is None:
            url = url or settings_value("SUPABASE_URL")
            key = key or settings_value("SUPABASE_SERVICE_KEY")
            if not url or not key:
                raise RuntimeError(
                    "Supabase is not configured. Set SUPABASE_URL and "
                    "SUPABASE_SERVICE_KEY (Streamlit secrets or environment) and "
                    "apply supabase/schema.sql."
                )
            from supabase import create_client

            client = create_client(url, key)
        self.client = client

    # ------------------------------------------------------------------ writes
    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        chunk_list = list(chunks)
        if not chunk_list:
            return 0
        rows = [
            chunk_row(self.owner, chunk, embed(chunk.content)) for chunk in chunk_list
        ]
        for start in range(0, len(rows), _BATCH_SIZE):
            batch = rows[start : start + _BATCH_SIZE]
            self.client.table(TABLE).upsert(batch).execute()  # type: ignore[attr-defined]
        return len(chunk_list)

    def delete_document(self, doc_name: str) -> None:
        self.client.table(TABLE).delete().eq("owner", self.owner).eq(  # type: ignore[attr-defined]
            "doc_name", doc_name
        ).execute()

    def clear(self) -> None:
        self.client.table(TABLE).delete().eq("owner", self.owner).execute()  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ reads
    def count(self) -> int:
        response = (
            self.client.table(TABLE)  # type: ignore[attr-defined]
            .select("id", count="exact")
            .eq("owner", self.owner)
            .execute()
        )
        return int(getattr(response, "count", 0) or 0)

    def all_chunks(self) -> list[DocumentChunk]:
        response = (
            self.client.table(TABLE)  # type: ignore[attr-defined]
            .select("id,doc_name,page,content")
            .eq("owner", self.owner)
            .execute()
        )
        return [row_to_chunk(row) for row in (response.data or [])]

    def query(
        self,
        query_text: str,
        n_results: int = 8,
        doc_name: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        params = match_params(self.owner, query_text, n_results)
        response = self.client.rpc("match_chunks", params).execute()  # type: ignore[attr-defined]
        hits: list[tuple[DocumentChunk, float]] = []
        for row in response.data or []:
            if doc_name and str(row.get("doc_name")) != doc_name:
                continue
            similarity = max(0.0, min(1.0, float(row.get("similarity", 0.0) or 0.0)))
            hits.append((row_to_chunk(row), similarity))
        return hits

    def documents_summary(self) -> list[dict]:
        """Owner-scoped statistics, using the same shape as the other stores."""
        summary: dict[str, dict] = {}
        for chunk in self.all_chunks():
            entry = summary.setdefault(
                chunk.doc_name,
                {"doc_name": chunk.doc_name, "chunks": 0, "pages": set(), "domains": set()},
            )
            entry["chunks"] += 1
            if chunk.page:
                entry["pages"].add(chunk.page)
            entry["domains"].update(detect_domains(chunk.content))

        return [
            {
                "doc_name": name,
                "chunks": summary[name]["chunks"],
                "pages": len(summary[name]["pages"]),
                "domains": sorted(d for d in summary[name]["domains"] if d),
            }
            for name in sorted(summary)
        ]


def settings_value(name: str) -> str | None:
    """Read a setting lazily so importing this module never needs config."""
    from config import settings

    return getattr(settings, name, None)
