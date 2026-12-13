"""Validate the full pipeline against the bundled real + synthetic corpus.

Run:  python scripts/validate_real_corpus.py
Uses a temporary ChromaDB store so the development index stays untouched.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.orchestrator import HelpdeskOrchestrator  # noqa: E402
from rag.document_processor import process_pdf  # noqa: E402
from rag.vector_store import VectorStore  # noqa: E402

SAMPLE_DIR = ROOT / "sample_documents"


def main() -> None:
    store = VectorStore(tempfile.mkdtemp(prefix="helpdesk_validate_"))
    started = time.time()
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        chunks = process_pdf(pdf, doc_name=pdf.stem, chunk_size=800, overlap=150)
        store.add_chunks(chunks)
        print(f"{pdf.stem[:55]:<58} {len(chunks):>5} chunks")
    print(f"indexed {store.count()} chunks in {time.time() - started:.1f}s\n")

    orchestrator = HelpdeskOrchestrator(store, top_k=8)
    scenarios = [
        ("CONFLICT", "What is the minimum attendance required for final-year students?"),
        ("UNANSWERABLE", "What is the penalty for late payment of hostel fees?"),
        ("SCHOLARSHIP", "When is the deadline to apply for the merit scholarship?"),
        ("LIBRARY", "What are the library timings and the late fee for books?"),
        ("EXAMS", "What is the revaluation window and fee for an exam?"),
        ("ATTENDANCE-SIMPLE", "What is the minimum attendance requirement?"),
    ]
    for label, question in scenarios:
        result = orchestrator.answer(question)
        print("=" * 100)
        print(f"{label} | {question}")
        print(
            f"domain={result.domain} verdict={result.verdict} "
            f"human_review={result.needs_human_review} confidence={result.confidence} "
            f"elapsed={result.elapsed_ms}ms"
        )
        print("answer:", result.answer.replace("\n", " | ")[:700])
        for index, citation in enumerate(result.citations, start=1):
            excerpt = (citation.text or "")[:110]
            print(f"  [{index}] {citation.doc_name} p.{citation.page}: {excerpt}")
        for conflict in result.conflicts:
            print("  CONFLICT:", conflict["topic"])
            for value in conflict["values"]:
                print(
                    f"    - {value['doc_name']} p.{value['page']} => "
                    f"{value['value']} | {value['excerpt'][:130]}"
                )
        print("checks:", [(c["name"], c["status"]) for c in result.checks])
        print("notes:", result.review_notes)
        if result.corrections:
            print("corrections:", result.corrections)
    print("=" * 100)


if __name__ == "__main__":
    main()
