"""FastAPI application for the Campus Policy Helpdesk."""

from __future__ import annotations

import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.orchestrator import HelpdeskOrchestrator
from agents.policy_agent import PolicyDraft
from config import settings
from llm.client import LLMClient
from models import Citation
from rag.document_processor import detect_domains, process_pdf
from rag.retriever import RetrievedChunk
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT_DIR / "static"
SAMPLE_DIR = (ROOT_DIR / settings.SAMPLE_DOCUMENTS_DIR).resolve()

VERSION = "1.0.0"

DEMO_SCENARIOS = [
    {
        "id": "attendance_conflict",
        "label": "Conflicting attendance circulars",
        "query": "What is the minimum attendance required for final-year students?",
        "expected": "Review Agent detects a conflict and escalates",
    },
    {
        "id": "unanswerable",
        "label": "Unanswerable: hostel late fee",
        "query": "What is the penalty for late payment of hostel fees?",
        "expected": "Insufficient evidence -> human review",
    },
    {
        "id": "reviewer_correction",
        "label": "Reviewer catches a hallucination",
        "query": "Show how the reviewer handles an unsupported claim.",
        "expected": "Corrected: a fabricated Rs. 500 fine is removed",
    },
    {
        "id": "scholarship",
        "label": "Scholarship deadline",
        "query": "When is the deadline to apply for the merit scholarship?",
        "expected": "Verified answer with citations",
    },
    {
        "id": "library",
        "label": "Library timings & late fee",
        "query": "What are the library timings and the late fee for books?",
        "expected": "Verified answer with citations",
    },
    {
        "id": "exams",
        "label": "Exam revaluation",
        "query": "What is the revaluation window and fee for an exam?",
        "expected": "Verified answer with citations",
    },
    {
        "id": "attendance_simple",
        "label": "Attendance rule",
        "query": "What is the minimum attendance requirement?",
        "expected": "Conflict escalation",
    },
]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class DeleteRequest(BaseModel):
    doc_name: str = Field(..., min_length=1, max_length=200)


def sanitize_doc_name(filename: str) -> str:
    """Keep a readable, path-safe document name derived from the filename."""
    stem = Path(filename or "").stem
    stem = re.sub(r"[^A-Za-z0-9 _\-().]+", "", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return (stem[:120] or "Untitled document")


def ingest_pdf(path: Path | bytes, doc_name: str, store: VectorStore) -> dict:
    """Extract, chunk, and index one PDF; replaces an existing document of the same name."""
    chunks = process_pdf(
        path,
        doc_name=doc_name,
        chunk_size=settings.CHUNK_SIZE,
        overlap=settings.CHUNK_OVERLAP,
    )
    store.delete_document(doc_name)
    store.add_chunks(chunks)
    pages = sorted({int(chunk.page) for chunk in chunks if chunk.page.isdigit()})
    domains: set[str] = set()
    for chunk in chunks:
        domains.update(detect_domains(chunk.content))
    return {
        "doc_name": doc_name,
        "chunks": len(chunks),
        "pages": len(pages),
        "domains": sorted(domains),
    }


def create_app(
    persist_dir: str | Path | None = None,
    autoload_samples: bool | None = None,
    llm: LLMClient | None = None,
) -> FastAPI:
    """Application factory (also used by tests with a temporary store)."""
    store = VectorStore(persist_dir or settings.CHROMA_PERSIST_DIR)
    llm_client = llm if llm is not None else LLMClient()
    orchestrator = HelpdeskOrchestrator(store, top_k=settings.TOP_K, llm=llm_client)
    samples_enabled = settings.AUTOLOAD_SAMPLES if autoload_samples is None else autoload_samples

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if samples_enabled and store.count() == 0 and SAMPLE_DIR.exists():
            logger.info("Indexing bundled sample documents from %s", SAMPLE_DIR)
            for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
                try:
                    ingest_pdf(pdf, pdf.stem, store)
                except Exception:
                    logger.exception("Failed to index sample %s", pdf.name)
        yield

    application = FastAPI(
        title="Campus Policy Helpdesk",
        description=(
            "A multi-agent RAG assistant for college handbooks and circulars. "
            "Query Agent -> Policy Agent -> Review Agent."
        ),
        version=VERSION,
        lifespan=lifespan,
    )
    application.state.store = store
    application.state.orchestrator = orchestrator
    application.state.llm = llm_client

    # The bundled UI is served from the same origin, so browser access is
    # limited to local development origins rather than every website.
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1)(?::\d+)?",
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ routes
    @application.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": VERSION,
            "documents": len(store.documents_summary()),
            "chunks": store.count(),
            "offline_capable": True,
            "embedding": settings.EMBEDDING_MODEL,
            "llm": {
                "provider": llm_client.provider,
                "model": llm_client.model,
                "available": llm_client.available,
                "label": llm_client.label,
            },
        }

    @application.get("/api/demo/scenarios")
    def demo_scenarios() -> dict:
        return {"ok": True, "scenarios": DEMO_SCENARIOS}

    @application.get("/api/documents")
    def list_documents() -> dict:
        return {
            "ok": True,
            "documents": store.documents_summary(),
            "total_chunks": store.count(),
        }

    @application.post("/api/upload")
    def upload(files: list[UploadFile] = File(...)) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files were supplied.")
        if len(files) > 10:
            raise HTTPException(
                status_code=400,
                detail="Please upload no more than 10 PDFs at a time.",
            )
        max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        uploaded: list[dict] = []
        errors: list[dict] = []

        for index, upload_file in enumerate(files):
            filename = upload_file.filename or f"document_{index}.pdf"
            if not filename.lower().endswith(".pdf"):
                errors.append({"file": filename, "error": "Only PDF files are supported."})
                continue
            if upload_file.size is not None and upload_file.size > max_bytes:
                errors.append(
                    {
                        "file": filename,
                        "error": f"File exceeds the {settings.MAX_UPLOAD_MB} MB upload limit.",
                    }
                )
                continue
            # Read at most one byte over the limit so a hostile upload cannot
            # force the whole file into memory before it is rejected.
            data = upload_file.file.read(max_bytes + 1)
            if not data:
                errors.append({"file": filename, "error": "The uploaded file is empty."})
                continue
            if len(data) > max_bytes:
                errors.append(
                    {
                        "file": filename,
                        "error": f"File exceeds the {settings.MAX_UPLOAD_MB} MB upload limit.",
                    }
                )
                continue
            if not data.startswith(b"%PDF"):
                errors.append({"file": filename, "error": "The file is not a valid PDF."})
                continue

            doc_name = sanitize_doc_name(filename)
            try:
                info = ingest_pdf(data, doc_name, store)
                uploaded.append(info)
            except ValueError as exc:
                errors.append({"file": filename, "error": str(exc)})
            except Exception:  # pragma: no cover - defensive
                logger.exception("Upload failed for %s", filename)
                errors.append(
                    {
                        "file": filename,
                        "error": (
                            "Could not process the PDF. Check that it is a valid, "
                            "text-based PDF."
                        ),
                    }
                )

        payload = {
            "ok": bool(uploaded),
            "uploaded": uploaded,
            "errors": errors,
            "documents": store.documents_summary(),
            "total_chunks": store.count(),
        }
        status_code = 200 if uploaded else 400
        return JSONResponse(status_code=status_code, content=payload)

    @application.post("/api/query")
    def query(payload: QueryRequest) -> dict:
        try:
            result = orchestrator.answer(payload.query, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "result": result.to_dict()}

    @application.post("/api/documents/delete")
    def delete_document(payload: DeleteRequest) -> dict:
        store.delete_document(payload.doc_name)
        return {
            "ok": True,
            "documents": store.documents_summary(),
            "total_chunks": store.count(),
        }

    @application.post("/api/reset")
    def reset() -> dict:
        store.clear()
        return {"ok": True, "documents": [], "total_chunks": 0}

    @application.post("/api/demo/reviewer-check")
    def reviewer_check() -> dict:
        """Run the real Review Agent over a deliberately seeded draft.

        The extractive Policy Agent cannot normally hallucinate a fee, so this
        fixed demo seeds one unsupported sentence. It exists to show the review
        gate in action and is labelled as simulated in the response.
        """
        attendance_chunks = store.domain_chunks("attendance")
        evidence_chunk = next(
            (
                chunk
                for chunk in attendance_chunks
                if "75" in chunk.content
                and "attendance" in chunk.content.lower()
                and "500" not in chunk.content
            ),
            attendance_chunks[0] if attendance_chunks else None,
        )
        if evidence_chunk is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "No attendance document is indexed. Upload a handbook or load "
                    "the sample corpus before running this demo."
                ),
            )

        analysis = orchestrator.query_agent.analyze(
            "What is the minimum attendance requirement?"
        )
        supported = "A minimum of 75% attendance is mandatory for all students."
        fabricated = (
            "Students with attendance below 75% must pay a late fine of "
            "Rs. 500 per day."
        )
        evidence = RetrievedChunk(
            chunk=evidence_chunk,
            score=0.94,
            vector_score=0.9,
            lexical_score=0.82,
            domains=["attendance"],
        )
        draft = PolicyDraft(
            query=analysis.original_query,
            domain=analysis.domain,
            answer=f"• {supported} [1]\n• {fabricated} [1]",
            citations=[
                Citation(
                    evidence_chunk.doc_name,
                    evidence_chunk.page,
                    evidence_chunk.content,
                )
            ],
            citation_source_ids=[evidence_chunk.id],
            evidence=[evidence],
            used_evidence_ids=[evidence_chunk.id],
            confidence=0.78,
            generation="simulated",
        )
        # Scope this demonstration to the single cited handbook passage so the
        # outcome isolates the hallucination check (the full corpus also contains
        # an unrelated attendance conflict that would rightfully take precedence).
        started = time.perf_counter()
        review = orchestrator.review_agent.review(
            analysis, draft, candidate_chunks=[evidence_chunk]
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        trace = [
            {
                "agent": orchestrator.query_agent.name,
                "role": orchestrator.query_agent.role,
                "status": "completed",
                "summary": (
                    f"Classified the request as '{analysis.domain}' "
                    f"(confidence {analysis.confidence:.2f})."
                ),
                "details": {
                    "domain": analysis.domain,
                    "secondary_domains": analysis.secondary_domains,
                    "keywords": analysis.keywords,
                    "search_query": analysis.search_query,
                    "reasoning": analysis.reasoning,
                },
                "duration_ms": 0,
            },
            {
                "agent": orchestrator.policy_agent.name,
                "role": orchestrator.policy_agent.role,
                "status": "warning",
                "summary": (
                    "Produced a seeded draft containing one fabricated fine for "
                    "this demonstration; the reviewer must catch it."
                ),
                "details": {
                    "retrieved": [evidence.to_dict()],
                    "generation": "simulated",
                    "draft_confidence": draft.confidence,
                    "citations": len(draft.citations),
                },
                "duration_ms": 0,
            },
            {
                "agent": orchestrator.review_agent.name,
                "role": orchestrator.review_agent.role,
                "status": "corrected" if review.verdict == "corrected" else "escalated",
                "summary": (
                    f"Reviewer removed {len(review.corrections)} unsupported "
                    "statement(s) and released only grounded claims."
                ),
                "details": {
                    "verdict": review.verdict,
                    "needs_human_review": review.needs_human_review,
                    "coverage": round(review.coverage, 2),
                    "confidence": review.confidence,
                    "checks": review.checks,
                    "corrections": review.corrections,
                    "conflicts": [conflict.to_dict() for conflict in review.conflicts],
                },
                "duration_ms": elapsed_ms,
            },
        ]

        return {
            "ok": True,
            "simulated": True,
            "demo_note": (
                "Demonstration: the Policy Agent draft was deliberately seeded with "
                "a fabricated Rs. 500 fine. The Review Agent checked it against the "
                "indexed handbook and removed it."
            ),
            "result": {
                "query": analysis.original_query,
                "domain": analysis.domain,
                "secondary_domains": analysis.secondary_domains,
                "answer": review.final_answer,
                "citations": [
                    {"doc_name": citation.doc_name, "page": citation.page, "text": citation.text}
                    for citation in review.citations
                ],
                "verdict": review.verdict,
                "needs_human_review": review.needs_human_review,
                "confidence": review.confidence,
                "review_notes": review.notes,
                "corrections": review.corrections,
                "conflicts": [conflict.to_dict() for conflict in review.conflicts],
                "checks": review.checks,
                "trace": trace,
                "elapsed_ms": elapsed_ms,
                "generation": "simulated",
                "retrieved_count": 1,
                "simulated": True,
                "demo_note": (
                    "The Policy Agent draft was deliberately seeded with a "
                    "fabricated Rs. 500 fine. The Review Agent removed it."
                ),
            },
        }

    @application.post("/api/load-samples")
    def load_samples() -> dict:
        if not SAMPLE_DIR.exists():
            raise HTTPException(status_code=404, detail="No bundled sample documents found.")
        existing = {entry["doc_name"] for entry in store.documents_summary()}
        loaded: list[dict] = []
        skipped: list[str] = []
        failed: list[dict] = []
        for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
            doc_name = pdf.stem
            if doc_name in existing:
                skipped.append(doc_name)
                continue
            try:
                loaded.append(ingest_pdf(pdf, doc_name, store))
            except Exception as exc:
                failed.append({"file": pdf.name, "error": str(exc)})
        return {
            "ok": True,
            "loaded": loaded,
            "skipped": skipped,
            "failed": failed,
            "documents": store.documents_summary(),
            "total_chunks": store.count(),
        }

    # ------------------------------------------------------------------ static
    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/")
    def index():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"ok": True, "message": "Campus Policy Helpdesk API", "docs": "/docs"}

    return application


app = create_app()
