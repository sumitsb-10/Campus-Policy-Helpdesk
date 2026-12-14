"""FastAPI application for the Campus Policy Helpdesk."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.orchestrator import HelpdeskOrchestrator
from agents.reviewer_demo import run_reviewer_check
from api.rate_limit import LIMITED_PATHS, RateLimiter
from config import settings
from llm.client import LLMClient
from rag.ingest import ingest_pdf, sanitize_doc_name
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT_DIR / "static"
SAMPLE_DIR = (ROOT_DIR / settings.SAMPLE_DOCUMENTS_DIR).resolve()

VERSION = "1.0.0"

# Applied to every response. The UI is a same-origin static bundle with no inline
# scripts or styles, so a strict policy does not break it.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "img-src 'self' data:; "
        "style-src 'self'; "
        "script-src 'self'; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    ),
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}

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
    top_k: int | None = Field(default=None, ge=1, le=20)


class DeleteRequest(BaseModel):
    doc_name: str = Field(..., min_length=1, max_length=200)


def create_app(
    persist_dir: str | Path | None = None,
    autoload_samples: bool | None = None,
    llm: LLMClient | None = None,
    owner: str = "default",
) -> FastAPI:
    """Application factory (also used by tests with a temporary store)."""
    store = VectorStore(persist_dir or settings.CHROMA_PERSIST_DIR, owner=owner)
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

    production = settings.is_production
    application = FastAPI(
        title="Campus Policy Helpdesk",
        description=(
            "A multi-agent RAG assistant for college handbooks and circulars. "
            "LangGraph StateGraph: Query Agent -> Policy Agent -> Review Agent."
        ),
        version=VERSION,
        lifespan=lifespan,
        # Interactive API docs and the schema are development conveniences.
        docs_url=None if production else "/docs",
        redoc_url=None if production else "/redoc",
        openapi_url=None if production else "/openapi.json",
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

    allowed_hosts = settings.allowed_hosts
    if allowed_hosts:
        # Rejects requests whose Host header is not on the allowlist, which
        # blocks DNS-rebinding style attacks. Opt-in: set ALLOWED_HOSTS.
        application.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    elif production:
        logger.warning(
            "ENVIRONMENT=production but ALLOWED_HOSTS is empty; "
            "Host header validation is disabled."
        )

    limiter = RateLimiter(limit=settings.RATE_LIMIT_PER_MINUTE)

    @application.middleware("http")
    async def limit_expensive_requests(request, call_next):
        if request.method == "POST" and request.url.path in LIMITED_PATHS:
            client_host = request.client.host if request.client else "unknown"
            retry_after = limiter.check(client_host)
            if retry_after is not None:
                logger.warning("Rate limit hit by %s on %s", client_host, request.url.path)
                return JSONResponse(
                    status_code=429,
                    content={
                        "ok": False,
                        "detail": "Too many requests. Please wait and try again.",
                    },
                    headers={"Retry-After": str(max(1, int(retry_after) + 1))},
                )
        return await call_next(request)

    # Added last, so it wraps every other middleware: even a 400 from host
    # validation or a 429 from the limiter carries the browser-facing headers.
    @application.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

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
        """Run the real Review Agent over a deliberately seeded draft."""
        try:
            return run_reviewer_check(orchestrator)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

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
