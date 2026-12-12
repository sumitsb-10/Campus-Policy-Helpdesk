"""Orchestrator: runs Query -> Policy -> Review and records the handoff trace."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from agents.base import AgentStep
from agents.policy_agent import PolicyAgent
from agents.query_agent import QueryAgent
from agents.review_agent import ReviewAgent
from llm.client import LLMClient
from models import Citation
from rag.retriever import RagRetriever
from rag.vector_store import VectorStore


@dataclass
class PipelineResult:
    """Final response plus the full multi-agent trace."""

    query: str
    domain: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    verdict: str = "insufficient_evidence"
    needs_human_review: bool = True
    confidence: float = 0.0
    review_notes: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    elapsed_ms: int = 0
    generation: str = "extractive"
    retrieved_count: int = 0
    secondary_domains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "domain": self.domain,
            "secondary_domains": self.secondary_domains,
            "answer": self.answer,
            "citations": [
                {"doc_name": c.doc_name, "page": c.page, "text": c.text}
                for c in self.citations
            ],
            "verdict": self.verdict,
            "needs_human_review": self.needs_human_review,
            "confidence": self.confidence,
            "review_notes": self.review_notes,
            "corrections": self.corrections,
            "conflicts": self.conflicts,
            "checks": self.checks,
            "trace": self.trace,
            "elapsed_ms": self.elapsed_ms,
            "generation": self.generation,
            "retrieved_count": self.retrieved_count,
        }


class HelpdeskOrchestrator:
    """Coordinates the three agents over the shared policy index."""

    def __init__(
        self,
        store: VectorStore,
        top_k: int = 8,
        llm: LLMClient | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.query_agent = QueryAgent()
        self.retriever = RagRetriever(store, top_k=top_k)
        self.policy_agent = PolicyAgent(self.retriever, llm=llm)
        self.review_agent = ReviewAgent()

    def answer(self, query: str, top_k: int | None = None) -> PipelineResult:
        query = (query or "").strip()
        if not query:
            raise ValueError("Query must not be empty.")

        started = time.perf_counter()
        trace: list[AgentStep] = []

        # ---------------------------------------------------------- Query Agent
        step_started = time.perf_counter()
        analysis = self.query_agent.analyze(query)
        trace.append(
            AgentStep(
                agent=self.query_agent.name,
                role=self.query_agent.role,
                status="completed",
                summary=(
                    f"Classified the request as '{analysis.domain}' "
                    f"(confidence {analysis.confidence:.2f})."
                ),
                details={
                    "domain": analysis.domain,
                    "secondary_domains": analysis.secondary_domains,
                    "keywords": analysis.keywords,
                    "search_query": analysis.search_query,
                    "reasoning": analysis.reasoning,
                },
                duration_ms=int((time.perf_counter() - step_started) * 1000),
            )
        )

        # ---------------------------------------------------------- No documents
        if self.store.count() == 0:
            trace.append(
                AgentStep(
                    agent=self.policy_agent.name,
                    role=self.policy_agent.role,
                    status="warning",
                    summary="No documents are indexed yet.",
                    details={},
                )
            )
            trace.append(
                AgentStep(
                    agent=self.review_agent.name,
                    role=self.review_agent.role,
                    status="escalated",
                    summary="Cannot answer without source documents; human review required.",
                    details={"verdict": "insufficient_evidence"},
                )
            )
            return PipelineResult(
                query=query,
                domain=analysis.domain,
                answer=(
                    "No documents are indexed yet. Upload a college handbook or circular "
                    "PDF first, then ask your question."
                ),
                verdict="insufficient_evidence",
                needs_human_review=True,
                confidence=0.0,
                review_notes=["The document index is empty; no evidence can be retrieved."],
                trace=[step.to_dict() for step in trace],
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                secondary_domains=analysis.secondary_domains,
            )

        # --------------------------------------------------------- Policy Agent
        step_started = time.perf_counter()
        hits = self.retriever.retrieve(
            analysis.search_query,
            top_k=top_k,
            domain_hint=analysis.domain,
        )
        draft = self.policy_agent.draft(analysis, hits)
        trace.append(
            AgentStep(
                agent=self.policy_agent.name,
                role=self.policy_agent.role,
                status="completed" if draft.citations else "warning",
                summary=(
                    f"Retrieved {len(hits)} passage(s) and drafted an answer from "
                    f"{len(draft.citations)} cited passage(s) "
                    f"({draft.generation} mode)."
                ),
                details={
                    "retrieved": [hit.to_dict() for hit in hits[:6]],
                    "generation": draft.generation,
                    "draft_confidence": draft.confidence,
                    "citations": len(draft.citations),
                },
                duration_ms=int((time.perf_counter() - step_started) * 1000),
            )
        )

        # --------------------------------------------------------- Review Agent
        step_started = time.perf_counter()
        review = self.review_agent.review(analysis, draft, store=self.store)
        status = {
            "verified": "verified",
            "corrected": "corrected",
            "conflict": "escalated",
            "insufficient_evidence": "escalated",
        }[review.verdict]
        summary = {
            "verified": "All claims are grounded in the cited evidence.",
            "corrected": "Unsupported statements were corrected before release.",
            "conflict": "Conflicting documents detected; escalated for human review.",
            "insufficient_evidence": "Insufficient evidence; escalated for human review.",
        }[review.verdict]
        trace.append(
            AgentStep(
                agent=self.review_agent.name,
                role=self.review_agent.role,
                status=status,
                summary=summary,
                details={
                    "verdict": review.verdict,
                    "needs_human_review": review.needs_human_review,
                    "coverage": round(review.coverage, 2),
                    "confidence": review.confidence,
                    "checks": review.checks,
                    "corrections": review.corrections,
                    "conflicts": [conflict.to_dict() for conflict in review.conflicts],
                },
                duration_ms=int((time.perf_counter() - step_started) * 1000),
            )
        )

        return PipelineResult(
            query=query,
            domain=analysis.domain,
            answer=review.final_answer,
            citations=review.citations,
            verdict=review.verdict,
            needs_human_review=review.needs_human_review,
            confidence=review.confidence,
            review_notes=review.notes,
            corrections=review.corrections,
            conflicts=[conflict.to_dict() for conflict in review.conflicts],
            checks=review.checks,
            trace=[step.to_dict() for step in trace],
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            generation=draft.generation,
            retrieved_count=len(hits),
            secondary_domains=analysis.secondary_domains,
        )
