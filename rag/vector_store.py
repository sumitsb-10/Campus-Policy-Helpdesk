"""ChromaDB-backed vector store for policy chunks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import chromadb

from models import DocumentChunk
from rag.document_processor import detect_domains
from rag.embeddings import embed

COLLECTION_NAME = "policy_chunks"
_BATCH_SIZE = 256


class VectorStore:
    """Persistent ChromaDB store holding policy chunks and their embeddings."""

    def __init__(self, persist_dir: str | Path = "./chroma_db") -> None:
        self.persist_dir = str(persist_dir)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ writes
    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        """Embed and upsert chunks. Returns the number of chunks written."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        for start in range(0, len(chunk_list), _BATCH_SIZE):
            batch = chunk_list[start : start + _BATCH_SIZE]
            self.collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.content for chunk in batch],
                metadatas=[
                    {
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "domains": ",".join(detect_domains(chunk.content)) or "general",
                    }
                    for chunk in batch
                ],
                embeddings=[embed(chunk.content) for chunk in batch],
            )
        return len(chunk_list)

    def delete_document(self, doc_name: str) -> None:
        """Remove every chunk belonging to a document."""
        self.collection.delete(where={"doc_name": doc_name})

    def clear(self) -> None:
        """Drop and recreate the collection."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ reads
    def count(self) -> int:
        return int(self.collection.count())

    def all_chunks(self) -> list[DocumentChunk]:
        """Load every indexed chunk (used for conflict sweeps and listings)."""
        if self.count() == 0:
            return []
        result = self.collection.get(include=["documents", "metadatas"])
        chunks: list[DocumentChunk] = []
        for chunk_id, document, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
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
        """Vector search. Returns (chunk, cosine_similarity) pairs."""
        total = self.count()
        if total == 0:
            return []
        n = max(1, min(n_results, total))
        where = {"doc_name": doc_name} if doc_name else None
        result = self.collection.query(
            query_embeddings=[embed(query_text)],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        hits: list[tuple[DocumentChunk, float]] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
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

    # ------------------------------------------------------------------ stats
    def documents_summary(self) -> list[dict]:
        """Per-document chunk, page, and domain statistics."""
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

        documents = []
        for name in sorted(summary):
            entry = summary[name]
            documents.append(
                {
                    "doc_name": name,
                    "chunks": entry["chunks"],
                    "pages": len(entry["pages"]),
                    "domains": sorted(domain for domain in entry["domains"] if domain),
                }
            )
        return documents

    def domain_chunks(self, domain: str) -> list[DocumentChunk]:
        """All chunks that mention a domain (used by the review conflict sweep)."""
        return [chunk for chunk in self.all_chunks() if domain in detect_domains(chunk.content)]
