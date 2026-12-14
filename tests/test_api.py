"""API-level tests for the Campus Policy Helpdesk."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from api.app import create_app


def make_pdf(*paragraphs: str) -> bytes:
    """Create a small, text-extractable PDF for upload tests."""
    document = pymupdf.open()
    page = document.new_page()
    y = 72
    for paragraph in paragraphs:
        page.insert_textbox(
            pymupdf.Rect(72, y, 523, y + 70),
            paragraph,
            fontsize=11,
            fontname="helv",
            lineheight=1.35,
        )
        y += 85
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        persist_dir=tmp_path / "chroma",
        autoload_samples=False,
    )
    with TestClient(app) as test_client:
        yield test_client


def upload(client: TestClient, filename: str, data: bytes):
    return client.post(
        "/api/upload",
        files={"files": (filename, data, "application/pdf")},
    )


def test_app_scopes_its_store_to_the_configured_owner(tmp_path: Path) -> None:
    app = create_app(
        persist_dir=tmp_path / "chroma",
        autoload_samples=False,
        owner="Admin@Example.EDU",
    )
    assert app.state.store.owner == "admin@example.edu"


def test_health_and_empty_index(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["documents"] == 0
    assert payload["chunks"] == 0
    assert payload["llm"]["provider"] == "offline"

    documents = client.get("/api/documents").json()
    assert documents["documents"] == []
    assert documents["total_chunks"] == 0


def test_demo_scenarios_include_all_required_cases(client: TestClient) -> None:
    payload = client.get("/api/demo/scenarios").json()
    ids = {scenario["id"] for scenario in payload["scenarios"]}
    assert {"attendance_conflict", "unanswerable", "reviewer_correction"} <= ids


def test_upload_rejects_non_pdf(client: TestClient) -> None:
    response = client.post(
        "/api/upload",
        files={"files": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400
    payload = response.json()
    assert payload["ok"] is False
    assert payload["uploaded"] == []
    assert payload["errors"][0]["error"] == "Only PDF files are supported."


def test_upload_rejects_corrupt_pdf(client: TestClient) -> None:
    response = upload(client, "broken.pdf", b"%PDF-1.4 broken")
    assert response.status_code == 400
    payload = response.json()
    assert payload["ok"] is False
    assert payload["errors"]


def test_upload_query_and_delete_document(client: TestClient) -> None:
    data = make_pdf(
        "A minimum of 75% attendance is mandatory for all students.",
        "Students with attendance below 75% may be detained and will not be "
        "permitted to appear for the end semester examinations.",
    )
    upload_response = upload(client, "Attendance Policy.pdf", data)
    assert upload_response.status_code == 200
    uploaded = upload_response.json()["uploaded"]
    assert uploaded and uploaded[0]["doc_name"] == "Attendance Policy"
    assert uploaded[0]["chunks"] >= 1

    answer = client.post(
        "/api/query",
        json={"query": "What is the minimum attendance requirement?"},
    )
    assert answer.status_code == 200
    result = answer.json()["result"]
    assert result["domain"] == "attendance"
    assert result["verdict"] == "verified"
    assert result["needs_human_review"] is False
    assert "75%" in result["answer"]
    assert result["citations"]
    assert result["citations"][0]["doc_name"] == "Attendance Policy"
    assert [step["agent"] for step in result["trace"]] == [
        "Query Agent",
        "Policy Agent",
        "Review Agent",
    ]

    deleted = client.post(
        "/api/documents/delete",
        json={"doc_name": "Attendance Policy"},
    )
    assert deleted.status_code == 200
    assert deleted.json()["documents"] == []
    assert deleted.json()["total_chunks"] == 0


def test_reuploading_a_filename_replaces_its_chunks(client: TestClient) -> None:
    first = make_pdf(
        "A minimum of 75% attendance is mandatory for all students.",
        "Students below 75% attendance may be detained.",
    )
    second = make_pdf(
        "The Central Library is open from 8:00 AM to 9:00 PM on weekdays.",
        "Undergraduate students may borrow four books at a time.",
    )
    assert upload(client, "Policy.pdf", first).status_code == 200
    assert client.get("/api/documents").json()["total_chunks"] == 1

    assert upload(client, "Policy.pdf", second).status_code == 200
    payload = client.get("/api/documents").json()
    assert payload["total_chunks"] == 1
    assert [doc["doc_name"] for doc in payload["documents"]] == ["Policy"]

    answer = client.post(
        "/api/query",
        json={"query": "What are the library timings?"},
    ).json()["result"]
    assert answer["citations"]
    assert "75%" not in answer["answer"]
    assert "8:00 AM" in answer["answer"]


def test_query_top_k_does_not_mutate_shared_retriever(client: TestClient) -> None:
    data = make_pdf(
        "A minimum of 75% attendance is mandatory for all students.",
        "Students with attendance below 75% may be detained.",
    )
    assert upload(client, "Attendance Policy.pdf", data).status_code == 200
    original_top_k = client.app.state.orchestrator.retriever.top_k

    response = client.post(
        "/api/query",
        json={
            "query": "What is the minimum attendance requirement?",
            "top_k": 1,
        },
    )
    assert response.status_code == 200
    assert client.app.state.orchestrator.retriever.top_k == original_top_k


def test_upload_rejects_too_many_files(client: TestClient) -> None:
    files = [
        ("files", (f"document_{index}.pdf", b"%PDF-1.4", "application/pdf"))
        for index in range(11)
    ]
    response = client.post("/api/upload", files=files)
    assert response.status_code == 400
    assert "10" in response.json()["detail"]


def test_conflicting_circulars_are_escalated(client: TestClient) -> None:
    handbook = make_pdf(
        "A minimum of 75% attendance is mandatory for all students.",
        "Students below 75% attendance may be detained.",
    )
    circular = make_pdf(
        "In partial modification of the handbook, final-year B.Tech students may "
        "be permitted a minimum attendance of 70% during the placement season."
    )
    assert upload(client, "CMRIT Handbook.pdf", handbook).status_code == 200
    assert upload(client, "Attendance Circular.pdf", circular).status_code == 200

    response = client.post(
        "/api/query",
        json={"query": "What is the minimum attendance required for final-year students?"},
    )
    result = response.json()["result"]
    assert result["domain"] == "attendance"
    assert result["verdict"] == "conflict"
    assert result["needs_human_review"] is True
    assert result["conflicts"]
    values = result["conflicts"][0]["values"]
    assert {entry["value"] for entry in values} == {"70%", "75%"}
    assert "Conflicting evidence" in result["answer"]


def test_unanswerable_question_is_escalated_without_citations(client: TestClient) -> None:
    library = make_pdf(
        "The Central Library is open from 8:00 AM to 9:00 PM on weekdays.",
        "A late fee of Rs. 2 per book per day applies after the due date.",
    )
    assert upload(client, "Library Circular.pdf", library).status_code == 200

    response = client.post(
        "/api/query",
        json={"query": "What is the penalty for late payment of hostel fees?"},
    )
    result = response.json()["result"]
    assert result["verdict"] == "insufficient_evidence"
    assert result["needs_human_review"] is True
    assert result["citations"] == []
    assert "human review" in result["answer"].lower()
    assert any("do not contain enough evidence" in note for note in result["review_notes"])


def test_reviewer_correction_demo_removes_fabricated_fine(client: TestClient) -> None:
    handbook = make_pdf(
        "A minimum of 75% attendance is mandatory for all students.",
        "Students with attendance below 75% may be detained.",
    )
    assert upload(client, "Attendance Handbook.pdf", handbook).status_code == 200

    response = client.post("/api/demo/reviewer-check")
    assert response.status_code == 200
    payload = response.json()
    assert payload["simulated"] is True
    result = payload["result"]
    assert result["verdict"] == "corrected"
    assert result["needs_human_review"] is False
    assert "500" not in result["answer"]
    assert "75%" in result["answer"]
    assert result["corrections"]
    assert result["citations"]


def test_reviewer_demo_requires_attendance_documents(client: TestClient) -> None:
    response = client.post("/api/demo/reviewer-check")
    assert response.status_code == 409


def test_load_samples_and_reset(client: TestClient) -> None:
    loaded = client.post("/api/load-samples")
    assert loaded.status_code == 200
    payload = loaded.json()
    assert payload["loaded"]
    names = {document["doc_name"] for document in payload["documents"]}
    assert "CMRIT_Information_Handbook_2024-25" in names
    assert "Circular_Attendance_Relaxation_July_2025" in names

    reset = client.post("/api/reset")
    assert reset.status_code == 200
    assert reset.json()["documents"] == []
    assert client.get("/api/documents").json()["total_chunks"] == 0

# ------------------------------------------------------------------ hardening
def test_health_sets_security_headers(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_api_docs_are_available_in_development(client: TestClient) -> None:
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_api_docs_are_hidden_in_production(tmp_path: Path, monkeypatch) -> None:
    from config import settings

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    app = create_app(persist_dir=tmp_path / "chroma", autoload_samples=False)
    with TestClient(app) as production_client:
        assert production_client.get("/openapi.json").status_code == 404
        assert production_client.get("/docs").status_code == 404
        assert production_client.get("/api/health").status_code == 200


def test_production_rejects_unknown_hosts(tmp_path: Path, monkeypatch) -> None:
    from config import settings

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "ALLOWED_HOSTS", "helpdesk.example.edu")
    app = create_app(persist_dir=tmp_path / "chroma", autoload_samples=False)
    with TestClient(app) as production_client:
        assert (
            production_client.get("/api/health", headers={"host": "evil.example"}).status_code
            == 400
        )
        assert (
            production_client.get(
                "/api/health", headers={"host": "helpdesk.example.edu"}
            ).status_code
            == 200
        )

def test_static_ui_is_served_with_security_headers(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    # A strict same-origin CSP must not block the bundled UI's own assets.
    assert response.headers["content-security-policy"].startswith("default-src 'self'")
    assert response.headers["x-frame-options"] == "DENY"

def test_expensive_endpoints_are_rate_limited(tmp_path: Path, monkeypatch) -> None:
    from config import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 1)
    app = create_app(persist_dir=tmp_path / "chroma", autoload_samples=False)

    with TestClient(app) as limited_client:
        payload = {"query": "What is the attendance rule?"}
        first = limited_client.post("/api/query", json=payload)
        second = limited_client.post("/api/query", json=payload)

        assert first.status_code == 200
        assert second.status_code == 429
        assert int(second.headers["retry-after"]) >= 1
        assert second.headers["x-frame-options"] == "DENY"

        # Read-only endpoints are never limited.
        assert limited_client.get("/api/health").status_code == 200


def test_rate_limit_can_be_disabled(tmp_path: Path, monkeypatch) -> None:
    from config import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 0)
    app = create_app(persist_dir=tmp_path / "chroma", autoload_samples=False)

    with TestClient(app) as unlimited_client:
        statuses = {
            unlimited_client.post("/api/query", json={"query": "attendance rules"}).status_code
            for _ in range(5)
        }

    assert statuses == {200}
