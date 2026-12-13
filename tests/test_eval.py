"""Golden-set evaluation of the full agent pipeline.

This suite pins the behaviour the demo depends on: grounded answers cite the
right document and page, contradictory circulars are escalated, unanswerable
questions release no citations, and the reviewer removes a seeded fabrication.

It runs the same in-memory store and orchestrator as the hosted app, so a
regression in retrieval, the agents, or the review gate fails CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.orchestrator import HelpdeskOrchestrator
from agents.reviewer_demo import run_reviewer_check
from rag.ingest import ingest_pdf
from rag.memory_store import MemoryVectorStore

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT_DIR / "eval" / "golden.json"
SAMPLE_DIR = ROOT_DIR / "sample_documents"


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def orchestrator() -> HelpdeskOrchestrator:
    store = MemoryVectorStore(owner="eval")
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        ingest_pdf(pdf, pdf.stem, store)
    return HelpdeskOrchestrator(store, top_k=8)


def run_case(orchestrator: HelpdeskOrchestrator, case: dict) -> dict:
    if case.get("kind") == "seeded_review":
        return run_reviewer_check(orchestrator)["result"]
    return orchestrator.answer(case["query"]).to_dict()


def test_golden_set_is_not_empty() -> None:
    golden = load_golden()
    assert len(golden["cases"]) >= 8
    assert all(case.get("expected_verdict") for case in golden["cases"])


@pytest.mark.parametrize("case", load_golden()["cases"], ids=lambda case: case["id"])
def test_golden_case(orchestrator: HelpdeskOrchestrator, case: dict) -> None:
    result = run_case(orchestrator, case)

    assert result["verdict"] == case["expected_verdict"], (
        f"{case['id']}: expected verdict {case['expected_verdict']}, "
        f"got {result['verdict']}"
    )
    assert result["needs_human_review"] is case["expected_review"]

    if case.get("expected_doc"):
        assert result["citations"], f"{case['id']}: no citations were released"
        top = result["citations"][0]
        assert top["doc_name"] == case["expected_doc"], (
            f"{case['id']}: top citation was {top['doc_name']}, "
            f"expected {case['expected_doc']}"
        )
        if case.get("expected_page"):
            assert top["page"] == case["expected_page"], (
                f"{case['id']}: top citation page was {top['page']}, "
                f"expected {case['expected_page']}"
            )

    min_citations = case.get("min_citations", 1)
    assert len(result["citations"]) >= min_citations, (
        f"{case['id']}: expected at least {min_citations} citation(s), "
        f"got {len(result['citations'])}"
    )
    if min_citations == 0:
        assert result["citations"] == [], (
            f"{case['id']}: expected no citations, got "
            f"{len(result['citations'])}"
        )

    if case.get("forbidden"):
        assert case["forbidden"] not in result["answer"], (
            f"{case['id']}: answer still contains {case['forbidden']!r}"
        )


def test_golden_set_covers_every_verdict() -> None:
    verdicts = {case["expected_verdict"] for case in load_golden()["cases"]}
    assert verdicts == {
        "verified",
        "corrected",
        "conflict",
        "insufficient_evidence",
    }
