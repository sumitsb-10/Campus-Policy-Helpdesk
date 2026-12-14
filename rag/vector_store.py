"""ChromaDB-backed vector store for policy chunks.

One Chroma collection is shared by every tenant; isolation is enforced with an
``owner`` metadata field on each chunk and an owner-qualified storage id, so two
users can upload identically named (or identical) documents without colliding.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from models import DocumentChunk
from rag.document_processor import detect_domains
from rag.embeddings import embed
from rag.store_base import BaseChunkStore

COLLECTION_NAME = "policy_chunks"
_BATCH_SIZE = 256


class VectorStore(BaseChunkStore):
    """Persistent ChromaDB store holding policy chunks, scoped to one owner."""

    def __init__(
        self,
        persist_dir: str | Path = "./chroma_db",
        owner: str = "default",
    ) -> None:
        # Imported lazily so the Streamlit deployment can import the RAG package
        # without installing ChromaDB (it uses ``MemoryVectorStore`` instead).
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise RuntimeError(
                "ChromaDB is not installed. Run "
                "'pip install -r requirements-full.txt' for the persistent "
                "FastAPI app, or launch the Streamlit UI with "
                "'streamlit run streamlit_app.py' (in-memory store)."
            ) from exc

        super().__init__(owner=owner)
        self.persist_dir = str(persist_dir)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ helpers
    def _storage_id(self, chunk_id: str) -> str:
        """Namespace ids by tenant so identical uploads cannot overwrite."""
        return f"{self.owner}::{chunk_id}"

    # ------------------------------------------------------------------ writes
    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        """Embed and upsert chunks. Returns the number of chunks written."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        for start in range(0, len(chunk_list), _BATCH_SIZE):
            batch = chunk_list[start : start + _BATCH_SIZE]
            self.collection.upsert(
                ids=[self._storage_id(chunk.id) for chunk in batch],
                documents=[chunk.content for chunk in batch],
                metadatas=[
                    {
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "owner": self.owner,
                        "domains": ",".join(detect_domains(chunk.content)) or "general",
                    }
                    for chunk in batch
                ],
                embeddings=[embed(chunk.content) for chunk in batch],  # type: ignore[arg-type]
            )
        return len(chunk_list)

    def delete_document(self, doc_name: str) -> None:
        """Remove every chunk belonging to a document of this owner."""
        self.collection.delete(
            where={"$and": [{"owner": self.owner}, {"doc_name": doc_name}]}
        )

    def clear(self) -> None:
        """Remove this owner's chunks without touching other tenants."""
        self.collection.delete(where={"owner": self.owner})

    # ------------------------------------------------------------------ reads
    def _owner_where(self) -> dict:
        return {"owner": self.owner}

    def count(self) -> int:
        result = self.collection.get(where=self._owner_where(), include=[])
        return len(result.get("ids", []))

    def all_chunks(self) -> list[DocumentChunk]:
        """Load every chunk owned by this tenant."""
        result = self.collection.get(
            where=self._owner_where(), include=["documents", "metadatas"]
        )
        chunks: list[DocumentChunk] = []
        for chunk_id, document, metadata in zip(
            result.get("ids") or [],
            result.get("documents") or [],
            result.get("metadatas") or [],
            strict=False,
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_name=str((metadata or {}).get("doc_name", "unknown")),
                    page=str((metadata or {}).get("page", "")),
                    content=document or "",
                )
            )
        return chunks

    def query(
        self,
        query_text: str,
        n_results: int = 8,
        doc_name: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Vector search restricted to this owner. Returns (chunk, similarity)."""
        total = self.count()
        if total == 0:
            return []
        n = max(1, min(n_results, total))
        where: dict = self._owner_where()
        if doc_name:
            where = {"$and": [self._owner_where(), {"doc_name": doc_name}]}
        result = self.collection.query(
            query_embeddings=[embed(query_text)],  # type: ignore[arg-type]
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[tuple[DocumentChunk, float]] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            hits.append(
                (
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_name=str((metadata or {}).get("doc_name", "unknown")),
                        page=str((metadata or {}).get("page", "")),
                        content=document or "",
                    ),
                    similarity,
                )
            )
        return hits
