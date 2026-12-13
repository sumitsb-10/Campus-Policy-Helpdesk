"""In-memory chunk store used by the hosted Streamlit deployment.

Streamlit Community Cloud gives each app a single Python process, so the index
can live in memory: it is rebuilt from the bundled sample PDFs on cold start
and survives every rerun through ``st.cache_resource``.  Retrieval is exact
cosine similarity over the same deterministic embeddings the ChromaDB store
uses, so the agents behave identically with either backend.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

from models import DocumentChunk
from rag.embeddings import cosine, embed
from rag.store_base import BaseChunkStore


class MemoryVectorStore(BaseChunkStore):
    """Process-local vector store with the same interface as ``VectorStore``."""

    def __init__(self, owner: str = "default", *_: object, **__: object) -> None:
        # Extra constructor args are accepted and ignored so the store is a
        # drop-in replacement for the ChromaDB-backed one.
        super().__init__(owner=owner)
        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._lock = threading.RLock()

    def _key(self, chunk_id: str) -> str:
        """Namespace chunk ids by tenant so identical content cannot collide."""
        return f"{self.owner}::{chunk_id}"

    # ------------------------------------------------------------------ writes
    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        """Embed and upsert chunks. Returns the number of chunks written."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0
        with self._lock:
            for chunk in chunk_list:
                key = self._key(chunk.id)
                self._chunks[key] = chunk
                self._vectors[key] = embed(chunk.content)
        return len(chunk_list)

    def delete_document(self, doc_name: str) -> None:
        """Remove every chunk belonging to a document."""
        with self._lock:
            doomed = [
                chunk_id
                for chunk_id, chunk in self._chunks.items()
                if chunk.doc_name == doc_name
            ]
            for chunk_id in doomed:
                self._chunks.pop(chunk_id, None)
                self._vectors.pop(chunk_id, None)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._vectors.clear()

    # ------------------------------------------------------------------ reads
    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def all_chunks(self) -> list[DocumentChunk]:
        with self._lock:
            return list(self._chunks.values())

    def query(
        self,
        query_text: str,
        n_results: int = 8,
        doc_name: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Vector search. Returns (chunk, cosine_similarity) pairs."""
        with self._lock:
            if not self._chunks:
                return []
            snapshot = [
                (chunk_id, chunk)
                for chunk_id, chunk in self._chunks.items()
                if doc_name is None or chunk.doc_name == doc_name
            ]
            vectors = dict(self._vectors)

        if not snapshot:
            return []

        query_vector = embed(query_text)
        hits: list[tuple[DocumentChunk, float]] = []
        for chunk_id, chunk in snapshot:
            similarity = max(
                0.0, min(1.0, cosine(query_vector, vectors[chunk_id]))
            )
            hits.append((chunk, similarity))

        hits.sort(key=lambda item: item[1], reverse=True)
        return hits[: max(1, min(n_results, len(hits)))]
