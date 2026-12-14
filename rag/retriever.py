"""Hybrid (dense hashed-vector + lexical) passage retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from models import DocumentChunk
from rag.document_processor import DOMAIN_KEYWORDS
from rag.embeddings import keywords
from rag.store_base import BaseChunkStore


@dataclass
class RetrievedChunk:
    """A retrieved passage with its score breakdown."""

    chunk: DocumentChunk
    score: float = 0.0
    vector_score: float = 0.0
    lexical_score: float = 0.0
    domains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.id,
            "doc_name": self.chunk.doc_name,
            "page": self.chunk.page,
            "preview": self.chunk.content[:240],
            "score": round(self.score, 4),
            "vector_score": round(self.vector_score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "domains": self.domains,
        }


class RagRetriever:
    """Retrieves the passages most relevant to a policy question."""

    def __init__(self, store: BaseChunkStore, top_k: int = 8) -> None:
        self.store = store
        self.top_k = top_k

    @staticmethod
    def _lexical_score(query_terms: set[str], text: str) -> float:
        if not query_terms:
            return 0.0
        content_terms = set(keywords(text))
        if not content_terms:
            return 0.0
        overlap = query_terms & content_terms
        coverage = len(overlap) / len(query_terms)
        # Numeric tokens and long tokens are strong policy signals.
        numeric_hits = sum(1 for term in overlap if any(ch.isdigit() for ch in term))
        long_hits = sum(1 for term in overlap if len(term) >= 6)
        bonus = min(0.2, 0.05 * numeric_hits + 0.02 * long_hits)
        return min(1.0, coverage + bonus)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        domain_hint: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top-k passages for a question."""
        limit = top_k or self.top_k
        if self.store.count() == 0:
            return []

        candidates = self.store.query(
            query_text=query,
            n_results=max(limit * 4, 24),
        )
        query_terms = set(keywords(query))
        domain_needles = DOMAIN_KEYWORDS.get(domain_hint or "", ())

        scored: list[RetrievedChunk] = []
        for chunk, vector_score in candidates:
            lexical_score = self._lexical_score(query_terms, chunk.content)
            haystack = chunk.content.lower()
            domain_boost = (
                0.05
                if domain_needles and any(needle in haystack for needle in domain_needles)
                else 0.0
            )
            score = min(
                1.0,
                0.65 * vector_score + 0.35 * lexical_score + domain_boost,
            )
            domains = [
                domain
                for domain, needles in DOMAIN_KEYWORDS.items()
                if any(needle in haystack for needle in needles)
            ]
            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    vector_score=vector_score,
                    lexical_score=lexical_score,
                    domains=domains,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]

    def context_block(self, hits: list[RetrievedChunk]) -> str:
        """Format retrieved passages as numbered evidence for prompts/UI."""
        lines: list[str] = []
        for number, hit in enumerate(hits, start=1):
            lines.append(
                f"[S{number}] Source: {hit.chunk.doc_name} | Page {hit.chunk.page}\n"
                f"{hit.chunk.content.strip()}"
            )
        return "\n\n".join(lines)
