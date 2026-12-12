"""Run the bundled demonstration against a live server and save evidence.

Usage:
    1. Start the API:  uvicorn api.app:app --host 127.0.0.1 --port 8000
    2. Run:            python scripts/run_demo.py
    3. Inspect:        docs/demo/transcript.md and docs/demo/*.json

The script uses only the public HTTP API, so the transcript is exactly what a
reviewer sees in the web interface.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / "demo"

SCENARIOS = [
    (
        "verified_library",
        "Verified answer with citations -- library timings and late fee",
        "What are the library timings and the late fee for books?",
    ),
    (
        "verified_scholarship",
        "Verified answer with citations -- merit scholarship deadline",
        "When is the deadline to apply for the merit scholarship?",
    ),
    (
        "verified_exams",
        "Verified answer with citations -- revaluation window and fee",
        "What is the revaluation window and fee for an exam?",
    ),
    (
        "conflict_attendance",
        "Conflicting circulars -- Review Agent escalates",
        "What is the minimum attendance required for final-year students?",
    ),
    (
        "unanswerable_hostel_fee",
        "Unanswerable enquiry -- insufficient evidence, no invented policy",
        "What is the penalty for late payment of hostel fees?",
    ),
]


def wait_for_server(client: httpx.Client, base_url: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = client.get(f"{base_url}/api/health")
            if response.status_code == 200:
                return response.json()
        except Exception as exc:  # server not up yet
            last_error = exc
        time.sleep(0.5)
    raise SystemExit(
        f"Could not reach {base_url}/api/health within {timeout:.0f}s. "
        f"Start the server first. Last error: {last_error}"
    )


def ensure_documents(client: httpx.Client, base_url: str, health: dict) -> dict:
    if health.get("chunks", 0) > 0:
        return client.get(f"{base_url}/api/documents").json()
    response = client.post(f"{base_url}/api/load-samples")
    response.raise_for_status()
    return client.get(f"{base_url}/api/documents").json()


def excerpt(text: str | None, limit: int = 260) -> str:
    if not text:
        return ""
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[:limit].rstrip() + "..."


def render_transcript(health: dict, documents: dict, runs: list[dict]) -> str:
    lines: list[str] = []
    lines.append("# Campus Policy Helpdesk -- live demo transcript")
    lines.append("")
    lines.append(
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
        f"against `{health.get('version', 'unknown')}` in "
        f"`{health.get('llm', {}).get('label', 'unknown')}` mode."
    )
    lines.append("")
    lines.append("## Indexed corpus")
    lines.append("")
    lines.append(
        f"- **{len(documents.get('documents', []))} documents**, "
        f"**{documents.get('total_chunks', 0)} chunks**"
    )
    lines.append(
        f"- Embedding: `{health.get('embedding', 'unknown')}`; "
        f"LLM available: `{health.get('llm', {}).get('available', False)}`"
    )
    lines.append("")
    for document in documents.get("documents", []):
        lines.append(
            f"  - `{document['doc_name']}` -- {document['pages']} pages, "
            f"{document['chunks']} chunks"
        )
    lines.append("")

    for index, run in enumerate(runs, start=1):
        result = run["result"]
        lines.append(f"## {index}. {run['label']}")
        lines.append("")
        if run.get("simulated"):
            lines.append(f"> **Simulated draft:** {run.get('demo_note', '')}")
            lines.append("")
        lines.append(f"**Question:** {result.get('query', '')}")
        lines.append("")
        lines.append(
            f"**Verdict:** `{result.get('verdict')}` | "
            f"**Human review:** `{result.get('needs_human_review')}` | "
            f"**Confidence:** `{result.get('confidence')}` | "
            f"**Elapsed:** `{result.get('elapsed_ms')} ms`"
        )
        lines.append("")
        lines.append("### Answer")
        lines.append("")
        lines.append(result.get("answer", ""))
        lines.append("")

        citations = result.get("citations") or []
        lines.append(f"### Citations ({len(citations)})")
        lines.append("")
        if citations:
            for citation_index, citation in enumerate(citations, start=1):
                lines.append(
                    f"{citation_index}. **{citation['doc_name']}**, page "
                    f"{citation['page']} -- {excerpt(citation.get('text'))}"
                )
        else:
            lines.append("_None. The reviewer refused to release an unsupported answer._")
        lines.append("")

        conflicts = result.get("conflicts") or []
        if conflicts:
            lines.append("### Conflicts detected")
            lines.append("")
            for conflict in conflicts:
                lines.append(f"**{conflict['topic']}** ({conflict['severity']})")
                lines.append("")
                lines.append(conflict["summary"])
                lines.append("")
                for value in conflict["values"]:
                    lines.append(
                        f"- `{value['value']}` -- {value['doc_name']}, "
                        f"page {value['page']}: {excerpt(value['excerpt'], 180)}"
                    )
                lines.append("")

        corrections = result.get("corrections") or []
        if corrections:
            lines.append("### Reviewer corrections")
            lines.append("")
            for correction in corrections:
                lines.append(f"- {correction}")
            lines.append("")

        notes = result.get("review_notes") or []
        if notes:
            lines.append("### Reviewer notes")
            lines.append("")
            for note in notes:
                lines.append(f"- {note}")
            lines.append("")

        checks = result.get("checks") or []
        if checks:
            lines.append("### Review checks")
            lines.append("")
            for check in checks:
                lines.append(
                    f"- `{check['status']}` **{check['name']}** -- {check['detail']}"
                )
            lines.append("")

        trace = result.get("trace") or []
        if trace:
            lines.append("### Agent collaboration")
            lines.append("")
            lines.append("| Step | Agent | Status | Duration | Summary |")
            lines.append("| --- | --- | --- | ---: | --- |")
            for step_index, step in enumerate(trace, start=1):
                summary = str(step.get("summary", "")).replace("|", "\\|")
                lines.append(
                    f"| {step_index} | {step.get('agent')} | "
                    f"`{step.get('status')}` | {step.get('duration_ms', 0)} ms | "
                    f"{summary} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = args.base_url.rstrip("/")

    with httpx.Client(timeout=180.0) as client:
        health = wait_for_server(client, base_url, args.timeout)
        documents = ensure_documents(client, base_url, health)
        if not documents.get("total_chunks"):
            raise SystemExit("No documents are indexed and the sample corpus is missing.")

        runs: list[dict] = []
        for scenario_id, label, query in SCENARIOS:
            response = client.post(f"{base_url}/api/query", json={"query": query})
            response.raise_for_status()
            result = response.json()["result"]
            run = {"id": scenario_id, "label": label, "result": result}
            runs.append(run)
            (output_dir / f"{scenario_id}.json").write_text(
                json.dumps(run, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                f"{scenario_id:<28} verdict={result['verdict']:<22} "
                f"citations={len(result.get('citations', []))} "
                f"human_review={result['needs_human_review']}"
            )

        reviewer_response = client.post(f"{base_url}/api/demo/reviewer-check")
        reviewer_response.raise_for_status()
        reviewer = reviewer_response.json()
        reviewer_run = {
            "id": "reviewer_correction",
            "label": "Reviewer correction -- fabricated fee removed",
            "simulated": reviewer.get("simulated", True),
            "demo_note": reviewer.get("demo_note", ""),
            "result": reviewer["result"],
        }
        runs.append(reviewer_run)
        (output_dir / "reviewer_correction.json").write_text(
            json.dumps(reviewer_run, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"{'reviewer_correction':<28} verdict={reviewer['result']['verdict']:<22} "
            f"corrections={len(reviewer['result'].get('corrections', []))} "
            f"human_review={reviewer['result']['needs_human_review']}"
        )

        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "health": health,
            "documents": documents,
            "verdicts": {
                run["id"]: {
                    "verdict": run["result"]["verdict"],
                    "needs_human_review": run["result"]["needs_human_review"],
                    "citations": len(run["result"].get("citations", [])),
                    "corrections": len(run["result"].get("corrections", [])),
                    "conflicts": len(run["result"].get("conflicts", [])),
                }
                for run in runs
            },
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output_dir / "transcript.md").write_text(
            render_transcript(health, documents, runs),
            encoding="utf-8",
        )

    print(f"\nWrote evidence to {output_dir}")


if __name__ == "__main__":
    main()
