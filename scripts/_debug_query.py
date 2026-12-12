"""Debugging helper for retrieval and coverage behaviour.

Usage: python scripts/_debug_query.py "your question"
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.base import overlap_ratio, sentence_split  # noqa: E402
from agents.policy_agent import PolicyAgent  # noqa: E402
from agents.query_agent import QueryAgent  # noqa: E402
from rag.document_processor import process_pdf  # noqa: E402
from rag.embeddings import keywords  # noqa: E402
from rag.retriever import RagRetriever  # noqa: E402
from rag.vector_store import VectorStore  # noqa: E402

QUERY = sys.argv[1] if len(sys.argv) > 1 else "What are the library timings and the late fee for books?"

store = VectorStore(tempfile.mkdtemp(prefix="helpdesk_debug_"))
for pdf in sorted((ROOT / "sample_documents").glob("*.pdf")):
    store.add_chunks(process_pdf(pdf, doc_name=pdf.stem, chunk_size=800, overlap=150))

agent = QueryAgent()
analysis = agent.analyze(QUERY)
print("domain:", analysis.domain, "| keywords:", analysis.keywords, "| secondary:", analysis.secondary_domains)
retriever = RagRetriever(store, top_k=8)
hits = retriever.retrieve(analysis.search_query, domain_hint=analysis.domain)
print("\nRETRIEVED:")
for index, hit in enumerate(hits[:6], 1):
    print(f"[{index}] {hit.chunk.doc_name} p.{hit.chunk.page} score={hit.score:.3f}")
    print("   ", hit.chunk.content[:300].replace("\n", " / "))

from agents.policy_agent import _sentence_relevance  # noqa: E402

print("\nTOP SENTENCE CANDIDATES:")
candidates = []
for hit in hits:
    for sentence in sentence_split(hit.chunk.content):
        if 30 <= len(sentence) <= 500:
            score = _sentence_relevance(sentence, analysis)
            if score >= 0.05:
                candidates.append((score, sentence[:150].replace("\n", " "), hit.chunk.doc_name))
for score, sentence, doc in sorted(candidates, reverse=True)[:14]:
    print(f"  {score:.3f} | {doc[:28]:<30} | {sentence}")

draft = PolicyAgent(retriever).draft(analysis, hits)
print("\nDRAFT:", draft.answer)
print("citations:", [(c.doc_name, c.page) for c in draft.citations])
print("confidence:", draft.confidence)
print("\nSENTENCE COVERAGE:")
query_terms = set(analysis.keywords)
for sentence in sentence_split(draft.answer):
    text = sentence.lstrip("• ").strip()
    if not text or text.startswith(("Based", "Conflicting")):
        continue
    terms = set(keywords(text))
    print(
        f"  coverage={overlap_ratio(query_terms, terms):.2f} | {text[:160]}"
    )
print("\nQUERY TERMS:", query_terms)
