"""Data models for Campus Policy Helpdesk."""

from __future__ import annotations

from typing import Optional


class Citation:
    """Represents a citation to a source document."""

    __slots__ = ("doc_name", "page", "text")

    def __init__(self, doc_name: str, page: str | int, text: Optional[str] = None):
        """Initialize citation.

        Args:
            doc_name: Name of the document/source
            page: Page number or identifier
            text: Optional excerpt of the cited text
        """
        self.doc_name = str(doc_name)
        self.page = str(page)
        self.text = text

    def __repr__(self) -> str:
        return f"Citation(doc_name={self.doc_name!r}, page={self.page!r})"

    def __str__(self) -> str:
        if self.text:
            return f"[{self.doc_name}, p.{self.page}]: {self.text[:100]}..."
        return f"[{self.doc_name}, p.{self.page}]"


class ApiJsonResponse:
    """Standard JSON response envelope."""

    __slots__ = ("name", "response", "citations")

    def __init__(
        self,
        name: str,
        response: str,
        citations: Optional[list[Citation]] = None,
    ):
        """Initialize response.

        Args:
            name: Response identifier/category
            response: The answer/main content
            citations: Optional list of Citation objects
        """
        self.name = name
        self.response = response
        self.citations = citations if citations else []

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "response": self.response,
            "citations": [
                {"doc_name": c.doc_name, "page": c.page, "text": c.text}
                if c.text
                else {"doc_name": c.doc_name, "page": c.page}
                for c in self.citations
            ],
        }

    def __repr__(self) -> str:
        return f"ApiJsonResponse(name={self.name!r}, response_len={len(self.response)}, citations={len(self.citations)})"


class DocumentChunk:
    """Represents a chunk of text extracted from a document."""

    __slots__ = ("id", "doc_name", "page", "content")

    def __init__(
        self,
        chunk_id: str,
        doc_name: str,
        page: str,
        content: str,
    ):
        """Initialize chunk.

        Args:
            chunk_id: Unique identifier for this chunk
            doc_name: Name of the source document
            page: Page number where this text appears
            content: The extracted text content
        """
        self.id = str(chunk_id)
        self.doc_name = str(doc_name)
        self.page = str(page)
        self.content = str(content)

    def __repr__(self) -> str:
        return f"DocumentChunk(id={self.id[:8]}..., doc={self.doc_name!r}, page={self.page!r})"

    def __str__(self) -> str:
        return f"Doc {self.doc_name} p{self.page}: {self.content[:80]}..."


class PolicyResponse:
    """Response from the Policy Agent with answer and citations."""

    __slots__ = ("query", "answer", "citations", "confidence")

    def __init__(
        self,
        query: str,
        answer: str,
        citations: Optional[list[Citation]] = None,
        confidence: float = 0.0,
    ):
        """Initialize policy response.

        Args:
            query: The user's original question
            answer: The generated answer text
            citations: List of Citation objects supporting the answer
            confidence: Confidence score 0.0 to 1.0 (higher = more certain)
        """
        self.query = str(query)
        self.answer = str(answer)
        self.citations = citations if citations else []
        self.confidence = float(confidence)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [
                {"doc_name": c.doc_name, "page": c.page, "text": c.text}
                if c.text
                else {"doc_name": c.doc_name, "page": c.page}
                for c in self.citations
            ],
            "confidence": self.confidence,
        }

    def __repr__(self) -> str:
        return (
            f"PolicyResponse(query={self.query[:40]}..., "
            f"confidence={self.confidence:.2f}, citations={len(self.citations)})"
        )
