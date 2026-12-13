"""Tests for the three agents and the orchestrated pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.orchestrator import HelpdeskOrchestrator
from agents.policy_agent import PolicyAgent, PolicyDraft
from agents.query_agent import QueryAgent
from agents.review_agent import (
    VERDICT_CONFLICT,
    VERDICT_CORRECTED,
    VERDICT_INSUFFICIENT,
    VERDICT_VERIFIED,
    ReviewAgent,
)
from models import Citation, DocumentChunk
from rag.retriever import RagRetriever, RetrievedChunk
from rag.vector_store import VectorStore


def chunk(chunk_id: str, doc: str, page: str, content: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=chunk_id, doc_name=doc, page=page, content=content)


HANDBOOK_ATTENDANCE = chunk(
    "h1",
    "CMRIT Handbook",
    "12",
    "A minimum of 75% attendance is mandatory for all students. "
    "Students with attendance below 75% may be detained and will not be "
    "permitted to appear for the end semester examinations.",
)
CIRCULAR_RELAX = chunk(
    "c1",
    "Attendance Circular July",
    "1",
    "In partial modification of the handbook, final-year B.Tech students may "
    "be permitted a minimum attendance of 70% during the placement season with "
    "approval of the Head of the Department.",
)
CIRCULAR_MANDATORY = chunk(
    "c2",
    "Attendance Circular August",
    "1",
    "The minimum attendance requirement of 75% remains in force for all "
    "students, including final-year students. Attendance below 65% shall not "
    "be condoned under any circumstances.",
)
LIBRARY = chunk(
    "l1",
    "Library Circular",
    "1",
    "The Central Library is open from 8:00 AM to 9:00 PM on weekdays. "
    "Undergraduate students may borrow four books for fourteen days. "
    "A late fee of Rs. 2 per book per day applies after the due date.",
)
SCHOLARSHIP = chunk(
    "s1",
    "Scholarship Circular",
    "2",
    "SC ST BC and EBC students may apply for the National Scholarship Portal "
    "scheme. Merit scholarship applications are due 15 November 2025. "
    "The annual family income limit is 2.5 lakh rupees.",
)
HOSTEL = chunk(
    "ho1",
    "Hostel Circular",
    "1",
    "Hostel residents must return before the 9:30 PM curfew. Leave forms must "
    "be submitted to the warden 24 hours in advance. Mess timings are 7:30 AM "
    "to 9:00 AM.",
)
GENERIC_LATE_FEE = chunk(
    "g1",
    "CMRIT Handbook",
    "39",
    "A late fee will be collected after the due date.",
)
HOSTEL_LATE_FEE = chunk(
    "ho2",
    "Hostel Fee Circular",
    "1",
    "A late fee of Rs. 100 per day will be charged for late payment of "
    "hostel fees.",
)
EXAM_FEES = chunk(
    "e1",
    "Exam Fee Circular",
    "1",
    "The revaluation fee is Rs. 500 per subject. The retotalling fee is "
    "Rs. 200 per subject.",
)
EXAM_FEES_CONFLICT = chunk(
    "e2",
    "Exam Fee Circular Revised",
    "1",
    "The revaluation fee is Rs. 600 per subject.",
)
LIBRARY_WEEKDAY = chunk(
    "lw",
    "Library Weekday Circular",
    "1",
    "The library is open from 8:00 AM to 9:00 PM on Monday to Friday.",
)
LIBRARY_SATURDAY = chunk(
    "ls",
    "Library Saturday Circular",
    "1",
    "The library is open from 9:00 AM to 5:00 PM on Saturday.",
)


def draft_from(
    query: str, answer: str, sources: list[DocumentChunk]
) -> tuple:
    """Build a review draft over explicit evidence for focused gate tests."""
    analysis = QueryAgent().analyze(query)
    citations = [
        Citation(source.doc_name, source.page, source.content)
        for source in sources
    ]
    draft = PolicyDraft(
        query=analysis.original_query,
        domain=analysis.domain,
        answer=answer,
        citations=citations,
        citation_source_ids=[source.id for source in sources],
        evidence=[hit(source) for source in sources],
        confidence=0.8,
    )
    return analysis, draft


def hit(source: DocumentChunk, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(chunk=source, score=score, vector_score=score, lexical_score=0.5)


# --------------------------------------------------------------------- QueryAgent
def test_query_agent_classifies_domains() -> None:
    agent = QueryAgent()
    assert agent.analyze("What is the minimum attendance required for final year?").domain == "attendance"
    assert agent.analyze("When is the scholarship application deadline?").domain == "scholarship"
    assert agent.analyze("What are the library timings on Saturday?").domain == "library"
    assert agent.analyze("What is the revaluation fee for an exam?").domain == "exams"
    assert agent.analyze("Can I bring a pet to the hostel?").domain == "hostel"


def test_query_agent_general_fallback() -> None:
    analysis = QueryAgent().analyze("Who won the football world cup in 2018?")
    assert analysis.domain == "general"
    assert analysis.confidence < 0.5
    assert analysis.keywords


def test_query_agent_rejects_empty() -> None:
    with pytest.raises(ValueError):
        QueryAgent().analyze("   ")


# -------------------------------------------------------------------- PolicyAgent
def test_policy_agent_builds_cited_extractive_answer(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks([HANDBOOK_ATTENDANCE, LIBRARY])
    retriever = RagRetriever(store, top_k=3)
    analysis = QueryAgent().analyze("What is the minimum attendance requirement?")
    hits = retriever.retrieve(analysis.search_query, domain_hint=analysis.domain)
    draft = PolicyAgent(retriever).draft(analysis, hits)

    assert draft.citations
    assert draft.answer
    assert "[1]" in draft.answer
    assert "75%" in draft.answer
    assert draft.confidence > 0
    cited = draft.citations[0]
    assert cited.doc_name == "CMRIT Handbook"
    assert cited.page == "12"


def test_policy_agent_without_evidence_is_explicit(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    retriever = RagRetriever(store)
    analysis = QueryAgent().analyze("What is the attendance rule?")
    draft = PolicyAgent(retriever).draft(analysis, [])
    assert "could not find" in draft.answer.lower()
    assert draft.citations == []
    assert draft.confidence == 0.0


# -------------------------------------------------------------------- ReviewAgent
def _draft_from(draft, analysis):
    return draft


def test_review_agent_verifies_grounded_answer(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks([HANDBOOK_ATTENDANCE])
    retriever = RagRetriever(store)
    analysis = QueryAgent().analyze("What is the minimum attendance requirement?")
    hits = retriever.retrieve(analysis.search_query, domain_hint=analysis.domain)
    draft = PolicyAgent(retriever).draft(analysis, hits)

    result = ReviewAgent().review(
        analysis, draft, store=store, candidate_chunks=[HANDBOOK_ATTENDANCE]
    )
    assert result.verdict == VERDICT_VERIFIED
    assert result.needs_human_review is False
    assert result.citations
    assert any(check["name"] == "Conflict scan" and check["status"] == "pass" for check in result.checks)


def test_review_agent_corrects_unsupported_claim(tmp_path: Path) -> None:
    analysis = QueryAgent().analyze("What is the minimum attendance requirement?")
    draft = PolicyAgent(RagRetriever(VectorStore(tmp_path / "c1"))).draft(analysis, [])
    # Build a draft with one supported bullet and one hallucinated bullet.
    draft.answer = (
        "• A minimum of 75% attendance is mandatory for all students [1].\n"
        "• The fine for absence is Rs. 500 per day [2]."
    )
    draft.citations = [
        Citation("CMRIT Handbook", "12", HANDBOOK_ATTENDANCE.content),
        Citation("Library Circular", "1", LIBRARY.content),
    ]
    draft.citation_source_ids = [HANDBOOK_ATTENDANCE.id, LIBRARY.id]
    draft.evidence = [hit(HANDBOOK_ATTENDANCE), hit(LIBRARY)]
    draft.confidence = 0.8

    result = ReviewAgent().review(
        analysis,
        draft,
        candidate_chunks=[HANDBOOK_ATTENDANCE, LIBRARY],
    )
    assert result.verdict == VERDICT_CORRECTED
    assert result.needs_human_review is False
    assert "500" not in result.final_answer
    assert "75%" in result.final_answer
    assert result.corrections
    assert len(result.citations) == 1


def test_review_agent_escalates_fully_unsupported_answer(tmp_path: Path) -> None:
    analysis = QueryAgent().analyze("What is the minimum attendance requirement?")
    draft = PolicyAgent(RagRetriever(VectorStore(tmp_path / "c2"))).draft(analysis, [])
    draft.answer = "• Students must pay a library fine of Rs. 500 per day [1]."
    draft.citations = [Citation("CMRIT Handbook", "12", HANDBOOK_ATTENDANCE.content)]
    draft.citation_source_ids = [HANDBOOK_ATTENDANCE.id]
    draft.evidence = [hit(HANDBOOK_ATTENDANCE)]
    draft.confidence = 0.7

    result = ReviewAgent().review(
        analysis, draft, candidate_chunks=[HANDBOOK_ATTENDANCE]
    )
    assert result.verdict == VERDICT_INSUFFICIENT
    assert result.needs_human_review is True
    assert result.citations == []
    assert result.confidence <= 0.2


def test_review_agent_detects_conflicting_circulars(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks([HANDBOOK_ATTENDANCE, CIRCULAR_RELAX, CIRCULAR_MANDATORY])
    retriever = RagRetriever(store, top_k=5)
    analysis = QueryAgent().analyze(
        "What is the minimum attendance required for final-year students?"
    )
    hits = retriever.retrieve(analysis.search_query, domain_hint=analysis.domain)
    draft = PolicyAgent(retriever).draft(analysis, hits)

    result = ReviewAgent().review(
        analysis,
        draft,
        store=store,
        candidate_chunks=[HANDBOOK_ATTENDANCE, CIRCULAR_RELAX, CIRCULAR_MANDATORY],
    )
    assert result.verdict == VERDICT_CONFLICT
    assert result.needs_human_review is True
    assert result.conflicts
    conflict = result.conflicts[0]
    assert conflict.topic == "Minimum attendance requirement"
    docs = {entry["doc_name"] for entry in conflict.values}
    assert {"CMRIT Handbook", "Attendance Circular July", "Attendance Circular August"} <= docs
    assert "70%" in result.final_answer or "75%" in result.final_answer


def test_review_agent_escalates_when_documents_cannot_answer(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks([LIBRARY, HOSTEL])
    retriever = RagRetriever(store, top_k=5)
    analysis = QueryAgent().analyze(
        "What is the penalty for late payment of hostel fees?"
    )
    hits = retriever.retrieve(analysis.search_query, domain_hint=analysis.domain)
    draft = PolicyAgent(retriever).draft(analysis, hits)

    result = ReviewAgent().review(
        analysis, draft, store=store, candidate_chunks=[LIBRARY, HOSTEL]
    )
    assert result.verdict == VERDICT_INSUFFICIENT
    assert result.needs_human_review is True
    assert "human review" in result.final_answer.lower()


def test_query_agent_keeps_fines_in_their_subject_context() -> None:
    agent = QueryAgent()
    hostel_fine = agent.analyze("What is the hostel fine for late payment?")
    assert {"hostel", "fees"} <= {
        hostel_fine.domain,
        *hostel_fine.secondary_domains,
    }
    assert agent.analyze("What is the penalty for ragging?").domain == "discipline"
    assert agent.analyze("What is the fine for late fee payment?").domain == "fees"


def test_review_agent_escalates_unlinked_subject_and_rule() -> None:
    """A hostel rule plus an unrelated late-fee sentence is not an answer."""
    analysis, draft = draft_from(
        "What is the hostel fine for late payment?",
        "• Hostel residents must return before the 9:30 PM curfew [1].\n"
        "• A late fee will be collected after the due date [2].",
        [HOSTEL, GENERIC_LATE_FEE],
    )
    result = ReviewAgent().review(
        analysis, draft, candidate_chunks=[HOSTEL, GENERIC_LATE_FEE]
    )
    assert result.verdict == VERDICT_INSUFFICIENT
    assert result.needs_human_review is True
    assert result.citations == []
    coverage_check = next(
        check for check in result.checks if check["name"] == "Evidence coverage"
    )
    assert "hostel" in coverage_check["detail"].lower()
    assert "fees" in coverage_check["detail"].lower()


def test_review_agent_accepts_a_linked_hostel_fee() -> None:
    analysis, draft = draft_from(
        "What is the hostel fine for late payment?",
        "• A late fee of Rs. 100 per day will be charged for late payment of "
        "hostel fees [1].",
        [HOSTEL_LATE_FEE],
    )
    result = ReviewAgent().review(
        analysis, draft, candidate_chunks=[HOSTEL_LATE_FEE]
    )
    assert result.verdict == VERDICT_VERIFIED
    assert result.needs_human_review is False
    assert result.citations


def test_review_agent_splits_paragraph_claims_before_grounding() -> None:
    """An LLM paragraph must not be reviewed as one giant claim."""
    analysis, draft = draft_from(
        "What is the minimum attendance requirement?",
        "A minimum of 75% attendance is mandatory for all students [1]. "
        "Students must obtain a written no-dues certificate from the Dean "
        "before borrowing [1].",
        [HANDBOOK_ATTENDANCE],
    )
    result = ReviewAgent().review(
        analysis, draft, candidate_chunks=[HANDBOOK_ATTENDANCE]
    )
    assert result.verdict == VERDICT_CORRECTED
    assert "no-dues" not in result.final_answer.lower()
    assert "75%" in result.final_answer
    assert result.corrections


def test_review_agent_rejects_swapped_numeric_rules() -> None:
    analysis, draft = draft_from(
        "What is the revaluation fee?",
        "• The revaluation fee is Rs. 200 and the retotalling fee is Rs. 500 [1].",
        [EXAM_FEES],
    )
    result = ReviewAgent().review(analysis, draft, candidate_chunks=[EXAM_FEES])
    assert result.verdict == VERDICT_INSUFFICIENT
    assert result.needs_human_review is True
    assert result.citations == []


def test_review_agent_detects_conflicting_fee_amounts() -> None:
    analysis, draft = draft_from(
        "What is the revaluation fee?",
        "• The revaluation fee is Rs. 500 per subject [1].",
        [EXAM_FEES],
    )
    result = ReviewAgent().review(
        analysis, draft, candidate_chunks=[EXAM_FEES, EXAM_FEES_CONFLICT]
    )
    assert result.verdict == VERDICT_CONFLICT
    assert result.needs_human_review is True
    assert result.conflicts
    assert result.conflicts[0].topic.startswith("Revaluation")
    assert {"Exam Fee Circular", "Exam Fee Circular Revised"} == {
        value["doc_name"] for value in result.conflicts[0].values
    }


def test_review_agent_accepts_compatible_library_schedules() -> None:
    analysis, draft = draft_from(
        "What are the library timings?",
        "• The library is open from 8:00 AM to 9:00 PM on Monday to Friday [1].",
        [LIBRARY_WEEKDAY],
    )
    result = ReviewAgent().review(
        analysis,
        draft,
        candidate_chunks=[LIBRARY_WEEKDAY, LIBRARY_SATURDAY],
    )
    assert result.verdict == VERDICT_VERIFIED
    assert result.conflicts == []


# -------------------------------------------------------------------- End-to-end
@pytest.fixture()
def seeded_store(tmp_path: Path) -> VectorStore:
    store = VectorStore(tmp_path / "chroma")
    store.add_chunks(
        [HANDBOOK_ATTENDANCE, CIRCULAR_RELAX, CIRCULAR_MANDATORY, LIBRARY, SCHOLARSHIP, HOSTEL]
    )
    return store


def test_orchestrator_conflict_escalation(seeded_store: VectorStore) -> None:
    orchestrator = HelpdeskOrchestrator(seeded_store, top_k=6)
    result = orchestrator.answer(
        "What is the minimum attendance required for final-year students?"
    )
    payload = result.to_dict()
    assert payload["domain"] == "attendance"
    assert payload["verdict"] == VERDICT_CONFLICT
    assert payload["needs_human_review"] is True
    assert payload["conflicts"]
    assert [step["agent"] for step in payload["trace"]] == [
        "Query Agent",
        "Policy Agent",
        "Review Agent",
    ]
    assert payload["trace"][2]["status"] == "escalated"


def test_orchestrator_verified_scholarship_answer(seeded_store: VectorStore) -> None:
    orchestrator = HelpdeskOrchestrator(seeded_store, top_k=6)
    result = orchestrator.answer(
        "When is the deadline to apply for the merit scholarship?"
    )
    assert result.domain == "scholarship"
    assert result.verdict == VERDICT_VERIFIED
    assert result.needs_human_review is False
    assert result.citations
    assert any("Scholarship" in citation.doc_name for citation in result.citations)
    assert "15 November 2025" in result.answer


def test_orchestrator_unanswerable_enquiry(seeded_store: VectorStore) -> None:
    orchestrator = HelpdeskOrchestrator(seeded_store, top_k=6)
    result = orchestrator.answer(
        "What is the penalty for late payment of hostel fees?"
    )
    assert result.verdict == VERDICT_INSUFFICIENT
    assert result.needs_human_review is True
    assert "human review" in result.answer.lower()


def test_orchestrator_empty_index(tmp_path: Path) -> None:
    orchestrator = HelpdeskOrchestrator(VectorStore(tmp_path / "empty"), top_k=4)
    result = orchestrator.answer("What is the attendance policy?")
    assert result.verdict == VERDICT_INSUFFICIENT
    assert "upload" in result.answer.lower()
    assert len(result.trace) == 3


def test_orchestrator_is_a_compiled_langgraph(seeded_store: VectorStore) -> None:
    orchestrator = HelpdeskOrchestrator(seeded_store, top_k=4)
    assert type(orchestrator.graph).__name__ == "CompiledStateGraph"

    nodes = set(orchestrator.graph.get_graph().nodes)
    assert {"query_agent", "policy_agent", "review_agent", "no_documents"} <= nodes

    edges = {(edge.source, edge.target) for edge in orchestrator.graph.get_graph().edges}
    assert ("query_agent", "policy_agent") in edges
    assert ("policy_agent", "review_agent") in edges
    assert ("review_agent", "__end__") in edges
    assert ("no_documents", "__end__") in edges
