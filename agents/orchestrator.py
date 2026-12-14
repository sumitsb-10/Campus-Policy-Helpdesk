"""LangGraph orchestrator: Query -> Policy -> Review with a visible handoff trace.

The three agents are deterministic Python steps, so they map directly onto a
LangGraph ``StateGraph``:

    query_agent ──▶ policy_agent ──▶ review_agent ──▶ END
          │
          └──▶ no_documents ──▶ END        (empty index)

Each node returns the next slice of typed state plus one ``AgentStep`` for the
trace, and the compiled graph is invoked by ``answer()``. The public interface is
unchanged: ``HelpdeskOrchestrator.answer()`` still returns a ``PipelineResult``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agents.base import AgentStep
from agents.policy_agent import PolicyAgent, PolicyDraft
from agents.query_agent import QueryAgent, QueryAnalysis
from agents.review_agent import ReviewAgent, ReviewResult
from llm.client import LLMClient
from models import Citation
from rag.retriever import RagRetriever, RetrievedChunk
from rag.store_base import BaseChunkStore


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


class HelpdeskState(TypedDict, total=False):
    """State threaded through the LangGraph nodes."""

    query: str
    top_k: int | None
    started: float
    trace: list[AgentStep]
    analysis: QueryAnalysis
    hits: list[RetrievedChunk]
    draft: PolicyDraft
    review: ReviewResult
    empty: bool
    result: PipelineResult


class HelpdeskOrchestrator:
    """Coordinates the three agents as a compiled LangGraph state machine."""

    GRAPH_NODES = ("query_agent", "policy_agent", "review_agent", "no_documents")

    def __init__(
        self,
        store: BaseChunkStore,
        top_k: int = 8,
        llm: LLMClient | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.query_agent = QueryAgent()
        self.retriever = RagRetriever(store, top_k=top_k)
        self.policy_agent = PolicyAgent(self.retriever, llm=llm)
        self.review_agent = ReviewAgent()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        """Define and compile the Query -> Policy -> Review graph."""
        graph = StateGraph(HelpdeskState)
        graph.add_node("query_agent", self._query_node)
        graph.add_node("policy_agent", self._policy_node)
        graph.add_node("review_agent", self._review_node)
        graph.add_node("no_documents", self._no_documents_node)

        graph.set_entry_point("query_agent")
        graph.add_conditional_edges(
            "query_agent",
            self._route_after_query,
            {
                "policy": "policy_agent",
                "empty": "no_documents",
            },
        )
        graph.add_edge("policy_agent", "review_agent")
        graph.add_edge("review_agent", END)
        graph.add_edge("no_documents", END)
        return graph.compile()

    @staticmethod
    def _route_after_query(state: HelpdeskState) -> str:
        """Skip drafting when the index is empty."""
        return "empty" if state.get("empty") else "policy"

    @staticmethod
    def _append_trace(
        state: HelpdeskState, step: AgentStep
    ) -> list[AgentStep]:
        return [*state.get("trace", []), step]

    # ------------------------------------------------------------------ nodes
    def _query_node(self, state: HelpdeskState) -> dict:
        step_started = time.perf_counter()
        analysis = self.query_agent.analyze(state["query"])
        step = AgentStep(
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
        return {
            "analysis": analysis,
            "empty": self.store.count() == 0,
            "trace": self._append_trace(state, step),
        }

    def _policy_node(self, state: HelpdeskState) -> dict:
        analysis = state["analysis"]
        step_started = time.perf_counter()
        hits = self.retriever.retrieve(
            analysis.search_query,
            top_k=state.get("top_k"),
            domain_hint=analysis.domain,
        )
        draft = self.policy_agent.draft(analysis, hits)
        step = AgentStep(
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
        return {
            "hits": hits,
            "draft": draft,
            "trace": self._append_trace(state, step),
        }

    def _review_node(self, state: HelpdeskState) -> dict:
        analysis = state["analysis"]
        draft = state["draft"]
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
        step = AgentStep(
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
        trace = self._append_trace(state, step)
        result = PipelineResult(
            query=state["query"],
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
            trace=[entry.to_dict() for entry in trace],
            elapsed_ms=int((time.perf_counter() - state["started"]) * 1000),
            generation=draft.generation,
            retrieved_count=len(state.get("hits", [])),
            secondary_domains=analysis.secondary_domains,
        )
        return {"review": review, "result": result, "trace": trace}

    def _no_documents_node(self, state: HelpdeskState) -> dict:
        """Terminal branch used when the index is empty."""
        analysis = state["analysis"]
        trace = state.get("trace", [])
        trace = [
            *trace,
            AgentStep(
                agent=self.policy_agent.name,
                role=self.policy_agent.role,
                status="warning",
                summary="No documents are indexed yet.",
                details={},
            ),
            AgentStep(
                agent=self.review_agent.name,
                role=self.review_agent.role,
                status="escalated",
                summary="Cannot answer without source documents; human review required.",
                details={"verdict": "insufficient_evidence"},
            ),
        ]
        result = PipelineResult(
            query=state["query"],
            domain=analysis.domain,
            answer=(
                "No documents are indexed yet. Upload a college handbook or circular "
                "PDF first, then ask your question."
            ),
            verdict="insufficient_evidence",
            needs_human_review=True,
            confidence=0.0,
            review_notes=["The document index is empty; no evidence can be retrieved."],
            trace=[entry.to_dict() for entry in trace],
            elapsed_ms=int((time.perf_counter() - state["started"]) * 1000),
            secondary_domains=analysis.secondary_domains,
        )
        return {"result": result, "trace": trace}

    # ------------------------------------------------------------------ public
    def answer(self, query: str, top_k: int | None = None) -> PipelineResult:
        """Run the compiled graph and return the final response."""
        query = (query or "").strip()
        if not query:
            raise ValueError("Query must not be empty.")

        final_state = self.graph.invoke(
            {
                "query": query,
                "top_k": top_k,
                "started": time.perf_counter(),
                "trace": [],
            }
        )
        return final_state["result"]
