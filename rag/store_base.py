"""Read-only helpers shared by every chunk store backend.

Both the persistent ChromaDB store (Docker/FastAPI) and the in-memory store
(Streamlit) expose the same statistics so the agents and the UI never need to
know which backend is in use.
"""

from __future__ import annotations

from collections.abc import Iterable

from models import DocumentChunk
from rag.document_processor import detect_domains

DEFAULT_OWNER = "default"


def normalise_owner(owner: str | None) -> str:
    """Stable tenant key: trimmed, lower-cased, never empty."""
    return (owner or "").strip().lower() or DEFAULT_OWNER


class BaseChunkStore:
    """Statistics helpers built on ``all_chunks``.

    Every store instance is scoped to a single tenant (``owner``).  Reads are
    filtered by owner and writes are tagged with it, so one user's handbook can
    never be retrieved, listed, or deleted by another user.
    """

    def __init__(self, owner: str = "default") -> None:
        self.owner = normalise_owner(owner)

    def count(self) -> int:  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> int:  # pragma: no cover
        raise NotImplementedError

    def delete_document(self, doc_name: str) -> None:  # pragma: no cover
        raise NotImplementedError

    def clear(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def query(
        self,
        query_text: str,
        n_results: int = 8,
        doc_name: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:  # pragma: no cover
        raise NotImplementedError

    def all_chunks(self) -> list[DocumentChunk]:  # pragma: no cover
        raise NotImplementedError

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
                    "doc_name": entry["doc_name"],
                    "chunks": entry["chunks"],
                    "pages": len(entry["pages"]),
                    "domains": sorted(domain for domain in entry["domains"] if domain),
                }
            )
        return documents

    def domain_chunks(self, domain: str) -> list[DocumentChunk]:
        """All chunks that mention a domain (used by the review conflict sweep)."""
        return [chunk for chunk in self.all_chunks() if domain in detect_domains(chunk.content)]
