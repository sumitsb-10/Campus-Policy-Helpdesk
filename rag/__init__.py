"""RAG package: document processing, embeddings, storage, and retrieval."""

from rag.document_processor import (
    DOMAIN_KEYWORDS,
    chunk_page,
    clean_text,
    detect_domains,
    extract_pages,
    process_many,
    process_pdf,
)
from rag.embeddings import cosine, embed, keywords, tokenize
from rag.retriever import RagRetriever, RetrievedChunk
from rag.vector_store import VectorStore

__all__ = [
    "DOMAIN_KEYWORDS",
    "RagRetriever",
    "RetrievedChunk",
    "VectorStore",
    "chunk_page",
    "clean_text",
    "cosine",
    "detect_domains",
    "embed",
    "extract_pages",
    "keywords",
    "process_many",
    "process_pdf",
    "tokenize",
]
