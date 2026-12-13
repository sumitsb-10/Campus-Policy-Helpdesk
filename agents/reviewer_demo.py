"""Seeded-draft demonstration of the Review Agent's correction gate.

The extractive Policy Agent cannot normally hallucinate a fee, so this fixed
demonstration seeds one unsupported sentence into a draft and lets the real
Review Agent check it against the indexed handbook. It is shared by the FastAPI
demo endpoint and the Streamlit UI so both show the same behaviour.
"""

from __future__ import annotations

import time

from agents.orchestrator import HelpdeskOrchestrator
from agents.policy_agent import PolicyDraft
from models import Citation
from rag.retriever import RetrievedChunk

DEMO_QUERY = "What is the minimum attendance requirement?"
SUPPORTED_CLAIM = "A minimum of 75% attendance is mandatory for all students."
FABRICATED_CLAIM = (
    "Students with attendance below 75% must pay a late fine of Rs. 500 per day."
)
DEMO_NOTE = (
    "The Policy Agent draft was deliberately seeded with a fabricated Rs. 500 "
    "fine. The Review Agent removed it."
)


def run_reviewer_check(orchestrator: HelpdeskOrchestrator) -> dict:
    """Run the real reviewer over a deliberately seeded draft.

    Raises:
        ValueError: when no attendance document is indexed.
    """
    store = orchestrator.store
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
        raise ValueError(
            "No attendance document is indexed. Upload a handbook or load the "
            "sample corpus before running this demo."
        )

    analysis = orchestrator.query_agent.analyze(DEMO_QUERY)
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
        answer=f"• {SUPPORTED_CLAIM} [1]\n• {FABRICATED_CLAIM} [1]",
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
    # outcome isolates the hallucination check (the full corpus also contains an
    # unrelated attendance conflict that would rightfully take precedence).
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
                "Produced a seeded draft containing one fabricated fine for this "
                "demonstration; the reviewer must catch it."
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
            "demo_note": DEMO_NOTE,
        },
    }
