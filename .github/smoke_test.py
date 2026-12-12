"""Smoke-test a running helpdesk container through its public HTTP API.

Run after the container is healthy:
    python .github/smoke_test.py [base_url]

This is intentionally dependency-free so it can run on a bare CI runner.
"""

from __future__ import annotations

import json
import sys
import urllib.request

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")


def request(path: str, payload: dict | None = None) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def query(question: str) -> dict:
    return request("/api/query", {"query": question})["result"]


def main() -> None:
    health = request("/api/health")
    assert health["status"] == "ok", health
    assert health["documents"] == 8, health
    assert health["chunks"] == 728, health
    assert health["offline_capable"] is True, health
    print(f"health: {health['documents']} documents, {health['chunks']} chunks")

    scholarship = query("When is the deadline to apply for the merit scholarship?")
    assert scholarship["verdict"] == "verified", scholarship
    assert scholarship["needs_human_review"] is False, scholarship
    assert scholarship["citations"], scholarship
    assert "15 November 2025" in scholarship["answer"], scholarship["answer"]
    for citation in scholarship["citations"]:
        assert citation["doc_name"], citation
        assert str(citation["page"]).isdigit(), citation
    print(
        "verified answer:",
        scholarship["verdict"],
        f"{len(scholarship['citations'])} citations",
    )

    conflict = query(
        "What is the minimum attendance required for final-year students?"
    )
    assert conflict["verdict"] == "conflict", conflict
    assert conflict["needs_human_review"] is True, conflict
    assert conflict["conflicts"], conflict
    print("conflict case:", conflict["verdict"], conflict["conflicts"][0]["topic"])

    unanswerable = query("What is the penalty for late payment of hostel fees?")
    assert unanswerable["verdict"] == "insufficient_evidence", unanswerable
    assert unanswerable["needs_human_review"] is True, unanswerable
    assert unanswerable["citations"] == [], unanswerable
    print("unanswerable case:", unanswerable["verdict"], "0 citations")

    corrected = request("/api/demo/reviewer-check", {})["result"]
    assert corrected["verdict"] == "corrected", corrected
    assert corrected["corrections"], corrected
    assert "500" not in corrected["answer"], corrected["answer"]
    print("reviewer correction:", corrected["verdict"], corrected["corrections"])

    print("All container smoke checks passed.")


if __name__ == "__main__":
    main()
