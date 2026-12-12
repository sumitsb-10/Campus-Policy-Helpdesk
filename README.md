<div align="center">

# 🎓 Campus Policy Helpdesk

**A verifiable multi-agent RAG assistant for college handbooks and circulars.**  
*Upload PDFs, ask a policy question, and get an answer grounded in exact document citations—or escalated to a human. Never invented.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Offline Ready](https://img.shields.io/badge/Mode-Offline_First-2EA44F?style=for-the-badge)](#configuration)
[![Tests](https://img.shields.io/badge/Tests-43_Passing-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](#tests)

[Quick Start](#-quick-start) • [Architecture](#%EF%B8%8F-architecture) • [Agent Pipeline](#-why-three-agents) • [API Reference](#-api-reference) • [Docker](#-docker-deployment)

</div>

---

## 🎯 Demo Outcomes at a Glance

The bundled corpus exercises four end-to-end verification outcomes:

| Outcome | Example Question | Verdict | Release Behavior |
| :--- | :--- | :---: | :--- |
| 🟢 **Grounded Answer** | *"What are the library timings and the late fee for books?"* | `verified` | Released with **2 exact citations** |
| 🟠 **Conflicting Rules** | *"What is the minimum attendance required for final-year students?"* | `conflict` | **Human review**, both rules surfaced |
| 🔴 **Unanswerable Enquiry** | *"What is the penalty for late payment of hostel fees?"* | `insufficient_evidence` | **Human review**, **0 citations** released |
| 🔵 **Reviewer Correction** | *Seeded draft containing a fabricated Rs. 500 fine* | `corrected` | Fabricated claim pruned before release |

> 📂 **Full Evidence:** Inspect complete JSON payloads and a readable transcript in [`docs/DEMO.md`](docs/DEMO.md) and [`docs/demo/`](docs/demo/).

---

## 🧠 Why Three Agents?

A single RAG call tends to blur retrieval, drafting, and verification. This architecture makes every handoff explicit, typed, and inspectable in the UI trace:

1. 🧭 **Query Agent** — Classifies the question into a primary policy domain, extracts search terms, and identifies secondary domains to probe.
2. 📝 **Policy Agent** — Retrieves evidence from ChromaDB and drafts an answer with numbered citations. Extractive by default so every sentence maps to a source; optionally uses an LLM for natural prose.
3. 🛡️ **Review Agent** — Splits the draft into atomic claims, verifies grounding against cited passages, checks numeric consistency, measures evidence coverage and subject anchoring, scans for cross-document contradictions, and issues the final release verdict.

### Agent Roles & Handoffs

| Agent | Consumes | Produces | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **Query Agent** | User question | `QueryAnalysis` *(domain, secondary domains, keywords, search query, confidence)* | Routes the question and expands institutional policy vocabulary. |
| **Policy Agent** | `QueryAnalysis` + retrieved chunks | `PolicyDraft` *(answer, citations, source IDs, confidence, generation mode)* | Selects evidence sentences and composes a cited draft. |
| **Review Agent** | `QueryAnalysis` + `PolicyDraft` + evidence | `ReviewResult` *(verdict, final answer, citations, corrections, conflicts, checks)* | Audits every claim, prunes unsupported text, re-cites, detects conflicts, and escalates. |

> 💡 All handoffs are serialized in `result.trace` and rendered live in the **"Agent collaboration"** panel of the web UI.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[🌐 Browser UI<br/>HTML / CSS / JS] -->|PDF upload| API[⚡ FastAPI]
    U -->|Question| API
    API --> ING[📄 PDF Ingestion<br/>PyMuPDF · Cleanup · Chunking]
    ING --> VS[(🗄️ ChromaDB<br/>Persistent Local Store)]
    API --> Q[🧭 Query Agent<br/>Domain + Keywords]
    Q -->|QueryAnalysis| P[📝 Policy Agent<br/>Retrieve + Draft]
    P <-->|Evidence / Citations| VS
    LLM[🤖 Optional LLM<br/>OpenAI or Ollama] -.->|Fluent Drafting| P
    P -->|PolicyDraft| R[🛡️ Review Agent<br/>Ground · Correct · Escalate]
    R -->|ReviewResult| API
    API --> U

    style U fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style API fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    style VS fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    style Q fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    style P fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    style R fill:#ffe4e6,stroke:#e11d48,stroke-width:2px,color:#881337
    style LLM fill:#f1f5f9,stroke:#64748b,stroke-dasharray: 5 5,color:#334155
