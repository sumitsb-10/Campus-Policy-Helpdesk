<div align="center">

# 🎓 Campus Policy Helpdesk

**A verifiable multi-agent RAG assistant for college handbooks and circulars.**  
*Upload PDFs, ask a policy question, and get an answer grounded in exact document citations—or escalated to a human. Never invented.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Offline Ready](https://img.shields.io/badge/Mode-Offline_First-2EA44F?style=for-the-badge)](#configuration)
[![Tests](https://img.shields.io/badge/Tests-95_Passing-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](#tests)
[![Streamlit App](https://img.shields.io/badge/Live_App-quadquery.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://quadquery.streamlit.app/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)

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

> ☁️ **Deployments:** live at <https://quadquery.streamlit.app/> (Streamlit Community Cloud, optional Supabase persistence) and packaged as a Docker/FastAPI image ([`Dockerfile`](Dockerfile), persistent ChromaDB, CI-verified). See [Streamlit Deployment](#-streamlit-deployment) and [Docker Deployment](#-docker-deployment).

---

## 🧠 Why Three Agents?

A single RAG call tends to blur retrieval, drafting, and verification. This project makes the handoffs explicit, typed, and inspectable — the three steps run as nodes in a **LangGraph `StateGraph`** (`agents/orchestrator.py`):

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

    subgraph LG[🔀 LangGraph StateGraph]
        Q[🧭 Query Agent<br/>Domain + Keywords] -->|QueryAnalysis| P[📝 Policy Agent<br/>Retrieve + Draft]
        P -->|PolicyDraft| R[🛡️ Review Agent<br/>Ground · Correct · Escalate]
    end

    API --> Q
    P <-->|Evidence / Citations| VS
    LLM[🤖 Optional LLM<br/>OpenAI or Ollama] -.->|Fluent Drafting| P
    R -->|ReviewResult| API
    API --> U
    S[☁️ Streamlit UI<br/>Hosted] -->|Question| Q
    ING --> MEM[(🧠 In-Memory Store<br/>Streamlit)]
    P <-->|Evidence / Citations| MEM

    style U fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style API fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    style VS fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    style Q fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    style P fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    style R fill:#ffe4e6,stroke:#e11d48,stroke-width:2px,color:#881337
    style LLM fill:#f1f5f9,stroke:#64748b,stroke-dasharray: 5 5,color:#334155
    style LG fill:#f8fafc,stroke:#334155,stroke-width:2px,stroke-dasharray: 4 4,color:#0f172a
```

---

## 🔍 RAG Pipeline

1. **Extract** — PyMuPDF reads each page; the processor normalizes layout noise
   and repeating page headers, rejoins broken paragraphs, and preserves page
   numbers.
2. **Chunk** — 800-character chunks with 150-character overlap, tagged with
   policy domains (attendance, exams, library, hostel, fees, scholarship,
   discipline).
3. **Embed** — `hashed-tf-v1`: a deterministic, dependency-free hashed
   term-frequency vector. ChromaDB is given explicit embeddings, so no embedding
   model is downloaded and the app works fully offline.
4. **Retrieve** — hybrid vector + lexical scoring with a small domain-relevance
   boost, top 8 passages by default.
5. **Draft** — the Policy Agent scores sentences, selects up to five grounded
   claims, favors currency/amount sentences for fee questions, and attaches a
   citation to each claim. Optional LLM drafting is verified the same way.
6. **Review** — claim splitting, citation validation, grounding, numeric
   consistency, aggregate evidence coverage (50% normal, 65% for general
   questions), subject-anchor checks, and cross-document conflict detection.
7. **Release** — verified/corrected answers are returned with renumbered
   citations; conflicts and unsupported enquiries are returned with an explicit
   escalation and no invented policy.

## ✅ Verdicts

| Verdict | Meaning | Human review |
|---------|---------|--------------|
| `verified` | Every released claim is grounded in the cited evidence; no conflict found. | No |
| `corrected` | Unsupported statements were removed or re-cited; the remaining answer is grounded. | No |
| `conflict` | Two or more documents state contradictory rules. Both sides are shown. | **Yes** |
| `insufficient_evidence` | The corpus does not support an answer to the question. No citations are released. | **Yes** |

## 🚀 Quick Start

**Requirements:** Python 3.13 (tested; 3.11+ should work), no API key, no
external model, no Docker.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-full.txt
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-full.txt
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

`requirements-full.txt` adds ChromaDB for the persistent FastAPI app. For the
Streamlit UI (which keeps its index in memory) install the lighter
`requirements.txt` instead and run `streamlit run streamlit_app.py`.

Open <http://127.0.0.1:8000>. On first start, `AUTOLOAD_SAMPLES=true` indexes the
bundled corpus in `sample_documents/` (8 PDFs, 728 chunks on a clean index). You
can also upload your own text-based PDFs or click **Sample corpus** in the
sidebar; uploaded PDFs add to the index until you remove them.

- Web UI: <http://127.0.0.1:8000/>
- OpenAPI docs: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/health>

### Replay the demo

With the server running:

```bash
python scripts/run_demo.py
```

This runs all six scenarios through the public HTTP API and rewrites
`docs/demo/transcript.md`, `summary.json`, and the per-scenario JSON files.

## ⚙️ Configuration

Copy `.env.example` to `.env` and edit as needed. `.env` is gitignored; never
commit real credentials.

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDER` | `offline` | `offline`, `openai`, or `ollama`. Offline uses extractive drafting. |
| `OPENAI_API_KEY` | unset | Only needed for `LLM_PROVIDER=openai`. |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint. |
| `OLLAMA_MODEL` | `llama3.1` | Ollama model name. |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Local ChromaDB persistence directory. |
| `EMBEDDING_MODEL` | `hashed-tf-v1` | Embedding strategy label. |
| `CHUNK_SIZE` | `800` | Chunk size in characters. |
| `CHUNK_OVERLAP` | `150` | Chunk overlap in characters. |
| `TOP_K` | `8` | Passages retrieved per question. |
| `SAMPLE_DOCUMENTS_DIR` | `./sample_documents` | Bundled corpus location. |
| `AUTOLOAD_SAMPLES` | `true` | Index samples automatically when the store is empty. |
| `MAX_UPLOAD_MB` | `25` | Per-file upload limit. |
| `HOST_PORT` | `8000` | Host port published by Docker Compose. |
| `ENVIRONMENT` | `development` | Informational environment label. |

### Optional LLM providers

The app never requires an LLM. To enable one:

```dotenv
# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# or local Ollama
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

At startup the client probes the provider. If it is unavailable, the app falls
back to offline extractive mode and reports that in `/api/health`. API keys are
never written to logs or returned by the API.

## 🔌 API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Version, document/chunk counts, embedding, LLM status. |
| `GET` | `/api/documents` | Indexed documents with page/chunk/domain summaries. |
| `POST` | `/api/upload` | Multipart `files` upload (max 10); validates PDF, size, and extractable text. |
| `POST` | `/api/query` | `{"query": "...", "top_k": 8}` → full pipeline result. |
| `POST` | `/api/documents/delete` | `{"doc_name": "..."}` removes one document. |
| `POST` | `/api/load-samples` | Index the bundled sample corpus (skips existing). |
| `POST` | `/api/reset` | Clear the entire index. |
| `GET` | `/api/demo/scenarios` | Demo question catalogue used by the UI. |
| `POST` | `/api/demo/reviewer-check` | Runs the real reviewer over a labelled, seeded draft. |

Example:

```bash
curl -s http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the revaluation window and fee for an exam?"}'
```

## 📚 Sample Documents

| Document | Type | Purpose |
|----------|------|---------|
| `CMRIT_Information_Handbook_2024-25.pdf` | Real handbook | Attendance, library, scholarship, hostel, and fee policies. |
| `VIT_BTech_IT_Curriculum_2019-20.pdf` | Real curriculum | Assessment and examination context. |
| `Circular_Attendance_Relaxation_July_2025.pdf` | Synthetic | Relaxes final-year attendance to 70% during placement season. |
| `Circular_Attendance_Mandatory_August_2025.pdf` | Synthetic | Keeps 75% in force and places the July circular in abeyance. |
| `Circular_Library_Access_2025.pdf` | Synthetic | Library hours, borrowing limits, renewals, late fees. |
| `Circular_Scholarship_Deadlines_2025.pdf` | Synthetic | NSP and merit scholarship deadlines, income limits, documents. |
| `Circular_Examination_Revaluation_2025.pdf` | Synthetic | Revaluation/re-totalling window, fees, exclusions. |
| `Circular_Hostel_Leave_2025.pdf` | Synthetic | Hostel leave, curfew, visitors, mess timings. |

The two attendance circulars deliberately contradict each other, and no document
answers the hostel late-fee question. The six circulars are plausible
demonstration documents, **not official CMRIT circulars**; see
[`sample_documents/README.md`](sample_documents/README.md) for provenance and
regeneration instructions.

## 🎬 Demo Evidence

[`docs/DEMO.md`](docs/DEMO.md) contains the scenario matrix and excerpts.
[`docs/demo/transcript.md`](docs/demo/transcript.md) is the full readable
transcript; the JSON files preserve the exact API responses.

The key results:

- **Conflict:** 75% (handbook and August circular), a 65% floor, and 70% (July
  circular) are all surfaced; the verdict is `conflict` with human review, not a
  silent choice.
- **Unanswerable:** the hostel late-fee question returns zero citations, an
  explicit "not enough evidence" answer, and reviewer notes naming the missing
  subject (`hostel`).
- **Correction:** a deliberately seeded Rs. 500/day fine is removed by the real
  reviewer; the response is labelled `"simulated": true` and the UI shows a
  "Seeded draft" badge.

## 🧪 Tests

```bash
python -m pytest -q
```

The suite covers:

- **RAG:** text extraction, cleaning, chunking, deterministic normalised
  embeddings, vector-store persistence, retrieval, and deletion.
- **Agents:** domain routing, grounded drafting, citation mapping, sentence-level
  claim splitting for paragraph-shaped LLM drafts, numeric-to-rule binding,
  subject/rule co-occurrence, fee and schedule conflicts, unsupported-claim
  pruning, and unanswerable escalation.
- **Orchestration:** the compiled LangGraph exposes the `query_agent`,
  `policy_agent`, `review_agent`, and `no_documents` nodes plus the expected
  edges, and all pipeline tests run through the graph.
- **API:** health, document listing, PDF upload validation, filename-based
  document replacement, querying without shared `top_k` mutation, deletion,
  sample loading, reset, and the reviewer-correction demo.
- **Streamlit deployment:** in-memory and Supabase store contracts, full pipeline
  parity over both, tenant isolation, OIDC identity resolution, and a headless
  `AppTest` that renders the hosted UI, submits a question, and checks the
  released citation.
- **Evaluation:** a golden set of eight questions pins the verdict, the top
  citation document and page, escalation flags, and the reviewer correction for
  every case (`tests/test_eval.py`, `docs/EVAL.md`).
- **CI:** lint (`ruff`), static types (`mypy`), and the full test suite on
  Python 3.11 and 3.13, plus an informational dependency audit.

Current status: **95 tests passing** (94 passed, 1 Supabase integration test
skipped without credentials; Python 3.13.3, Windows).

## 🔐 Multi-user Mode

The hosted app can run as a real multi-tenant site: each signed-in user gets a
private index, and uploads persist across restarts.

**Isolation.** Every chunk store is bound to an `owner` (the signed-in email).
ChromaDB tags rows with owner metadata and namespaces ids as
`<owner>::<chunk_id>`; `clear()` and `delete_document()` only touch the caller's
rows; every similarity query is filtered by owner. The in-memory and Supabase
backends follow the same contract.

**Identity.** `auth.py` resolves the tenant from Streamlit's native OIDC login
(`st.login()`), and falls back to a shared `demo` workspace when no provider is
configured — so local runs and tests need no credentials.

**Durable storage.** Point the app at Supabase Postgres + pgvector and uploads
survive reboots:

1. Create a Supabase project and run [`supabase/schema.sql`](supabase/schema.sql)
   in the SQL editor. It creates the `chunks` table, the owner-scoped
   `match_chunks` function, and revokes browser-level access.
2. Add secrets (Streamlit Cloud: **Settings → Secrets**):

   ```toml
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_SERVICE_KEY = "service-role-key"

   [auth]
   redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
   cookie_secret = "<random 32+ chars>"
   client_id = "<google client id>"
   client_secret = "<google client secret>"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```

3. Add `https://<your-app>.streamlit.app/oauth2callback` as an authorized
   redirect URI in your OIDC provider.

Without secrets the app stays on the in-memory index and the demo workspace; the
sidebar shows which backend and tenant are active.

## 🛡️ HTTP Hardening

The FastAPI deployment ships with browser-facing defaults in code, and the
production switch hides developer surfaces:

| Control | Development | `ENVIRONMENT=production` |
|---|---|---|
| `/docs`, `/redoc`, `/openapi.json` | served | `404` |
| `Host` header allowlist | skipped | enforced when `ALLOWED_HOSTS` is set |
| Rate limit on expensive POSTs | 60/min per client | 60/min per client |
| Security headers | always | always |

Every response carries `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a same-origin
`Content-Security-Policy` (no inline script or style), and a restrictive
`Permissions-Policy`. CORS stays limited to local development origins because the
bundled UI is same-origin. The middleware wraps host validation and the rate
limiter, so even rejected requests carry the headers.

`/api/query`, `/api/upload`, `/api/demo/reviewer-check`, and
`/api/load-samples` count against `RATE_LIMIT_PER_MINUTE` (default `60`, `0`
disables) and return `429` with `Retry-After` when exceeded. The limiter is an
in-process fixed window keyed by client address — correct for the single-process
Docker deployment; behind a reverse proxy all clients share the proxy address,
and a multi-replica deployment would need a shared store.

Set the allowlist when you expose the container behind a domain:

```bash
ENVIRONMENT=production
ALLOWED_HOSTS=helpdesk.example.edu,www.helpdesk.example.edu
```

`TrustedHostMiddleware` returns `400` for any other `Host`, which blocks
DNS-rebinding and Host-spoofing requests. Leaving `ALLOWED_HOSTS` empty keeps
host checking off (useful for `localhost` and CI) and logs a warning at startup
when `ENVIRONMENT=production`.


## ☁️ Streamlit Deployment

**Live app:** <https://quadquery.streamlit.app/>

The hosted deployment runs the same three agents and the same RAG pipeline as
the FastAPI app. `streamlit_app.py` is the entrypoint. It picks the store from
configuration: Supabase Postgres + pgvector when credentials are present,
otherwise `MemoryVectorStore` (Streamlit Community Cloud gives each app one
Python process with an ephemeral filesystem). Either way the store is scoped to
the signed-in user, and the bundled corpus is indexed on first load.

### Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open <http://localhost:8501>. The sidebar lists the indexed documents and lets
you upload PDFs or reload the sample corpus; the main page runs the six demo
scenarios and shows the full agent trace, citations, conflicts, and reviewer
corrections. The reviewer-correction scenario uses the same seeded draft as the
API's `/api/demo/reviewer-check`, so the fabricated Rs. 500 fine is really
pruned by the Review Agent.

### Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (already the default path for this project).
2. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
3. Select the repository, branch `main`, and main file path `streamlit_app.py`.
   No secrets are required for the default offline mode.
4. Deploy. Streamlit installs `requirements.txt` and starts
   `streamlit run streamlit_app.py`; the app indexes the eight bundled PDFs on
   first load.

This project is deployed at <https://quadquery.streamlit.app/>.

Optional LLM drafting is configured under **Settings → Secrets** with the same
keys as `.env` (for example `LLM_PROVIDER = "openai"` and
`OPENAI_API_KEY = "sk-..."`). Secrets are never committed; `.streamlit/secrets.toml`
is gitignored.

The hosted app is verified headlessly by `tests/test_streamlit_app.py`, which
runs the real script through `streamlit.testing.v1.AppTest`, asks a question, and
asserts that the scholarship deadline and its citation are rendered. The same
test runs in CI with only the hosted requirements installed
([`.github/workflows/streamlit.yml`](.github/workflows/streamlit.yml), latest green
run [49070888109](https://github.com/sumitsb-10/Campus-Policy-Helpdesk/actions/runs/49070888109)).
A matching Docker build and container smoke test is green in
[run 49070888112](https://github.com/sumitsb-10/Campus-Policy-Helpdesk/actions/runs/49070888112).

## 🐳 Docker Deployment

The repository includes a [`Dockerfile`](Dockerfile) and
[`docker-compose.yml`](docker-compose.yml) for a self-contained local deployment.
The image runs as a non-root user, persists ChromaDB in a volume, and exposes a
health check. Compose publishes the port on `127.0.0.1` only by default.

```bash
docker build -t campus-policy-helpdesk .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e LLM_PROVIDER=offline \
  -e AUTOLOAD_SAMPLES=true \
  -v helpdesk_chroma:/app/chroma_db \
  campus-policy-helpdesk
```

Or with Compose:

```bash
docker compose up --build
```

Then open <http://127.0.0.1:8000>. To use an LLM, set `LLM_PROVIDER` and the
relevant key in `.env` (Compose reads it) or pass environment variables.

> **Verification:** the image is built and smoke-tested in GitHub Actions on every
> push to `main` ([`.github/workflows/docker.yml`](.github/workflows/docker.yml)).
> The workflow starts the real container, waits for `/api/health` (8 documents,
> 728 chunks), then checks a cited answer, the attendance conflict, the
> unanswerable hostel-fee case, and the reviewer correction through the public
> API. Latest green run:
> [48926577973](https://github.com/sumitsb-10/Campus-Policy-Helpdesk/actions/runs/48926577973).
> The image installs `requirements-full.txt`; ChromaDB persistence lives in the
> `helpdesk_chroma` volume.

## 📁 Project Layout

```
agents/                 LangGraph orchestrator + Query, Policy, Review agents
api/app.py              FastAPI factory, routes, uploads, demo endpoints
streamlit_app.py        Hosted Streamlit UI (same agents, in-memory or Supabase index)
config.py               Pydantic settings (.env / Streamlit secrets support)
llm/client.py           Optional OpenAI/Ollama client with offline fallback
models.py               Citation and chunk data models
rag/                    Extraction, embeddings, stores, ingestion, retriever
sample_documents/       Demo corpus + provenance notes
scripts/                Sample generation, corpus validation, demo replay
static/                 Single-page HTML/CSS/JS interface
tests/                  RAG, agent, API, and Streamlit tests
.streamlit/config.toml  Hosted theme and server settings
docs/DEMO.md            Demo evidence and reproduction steps
docs/demo/              Captured transcript and raw API responses
Dockerfile              Container image
docker-compose.yml      Local/volume deployment
requirements.txt        FastAPI + Streamlit dependencies (no ChromaDB)
requirements-full.txt   Adds ChromaDB for the persistent/Docker app
```

## 🧭 Design Decisions

- **LangGraph for orchestration, not CrewAI.** The three agents are
  deterministic, typed steps, so a small `StateGraph` keeps every handoff
  explicit, testable, and offline; CrewAI's autonomous, prompt-driven crews would
  add an LLM dependency to a pipeline designed to run without one. The graph is
  compiled once and exposes its nodes and edges to tests.
- **Hashed term-frequency embeddings instead of sentence-transformers.** No model
  download, deterministic tests, and a fully offline first run. The trade-off is
  weaker semantic recall on paraphrased questions; the domain hints, lexical
  scoring, and optional LLM mitigate it.
- **Extractive drafting by default.** Every sentence maps to a source passage,
  which makes the reviewer's grounding check meaningful. LLM drafting is
  optional and goes through the same review gate.
- **Reviewer as a release gate, not a rewriter.** It prunes unsupported claims,
  re-cites where possible, and escalates conflicts rather than choosing a winner.
- **Local ChromaDB with explicit embeddings.** No external vector service; the
  index persists under `chroma_db/`, which is gitignored.
- **Two interchangeable stores.** The FastAPI/Docker app persists chunks in
  ChromaDB; the Streamlit deployment uses an in-memory store on the same
  `BaseChunkStore` contract. Retrieval is identical (cosine over the same
  embeddings), and both backends run the same agents, so hosting needs no
  database service.

## ⚠️ Limitations and Production Hardening

- **Scanned PDFs:** OCR is not supported. Image-only PDFs are rejected with a
  clear error.
- **API authentication:** the FastAPI service has no user login. Each process is
  bound to a single `owner` tenant, Compose binds it to `127.0.0.1`, and
  destructive routes (`/api/reset`, `/api/documents/delete`) rely on that plus the
  optional Host allowlist. Put it behind an authenticated reverse proxy before
  exposing it; the Streamlit app uses OIDC sign-in and per-user stores instead.
- **Rate limiting is per process:** the fixed-window limiter lives in memory, so a
  multi-replica deployment needs a shared counter (Redis or gateway limits).
- **Single-process local index:** ChromaDB is embedded and persistent; multiple
  writers/instances need coordination or a server deployment.
- **Heuristic review:** grounding, coverage, and conflict checks are
  deterministic heuristics, not formal verification. They are deliberately
  conservative, but a human remains the final authority for conflicts.
- **Uncalibrated confidence:** the score reflects retrieval/grounding signals,
  not the probability that an answer is correct. Trust the verdict and citations.
- **English, fixed domain taxonomy:** extend `rag/document_processor.py` and the
  query vocabulary to add policy areas or languages.
- **No conversation memory:** each question is answered independently.

## 🧰 Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Address already in use` | Stop the other process or use `--port 8001`. |
| "No documents are indexed yet" | Click **Sample corpus**, upload a PDF, or set `AUTOLOAD_SAMPLES=true`. |
| "appears to be a scanned/image-only PDF" | OCR the PDF first; the app only reads embedded text. |
| Empty or poor answers | Check `/api/documents`; upload the relevant handbook/circular rather than an unrelated PDF. |
| ChromaDB lock on Windows | Stop other server instances; the store is single-writer. |
| LLM configured but offline mode shown | Check the provider probe in `/api/health`; the app falls back when the key or server is unavailable. |
| Streamlit app bounces between the app and `share.streamlit.io` | The app is private or waking: sign in as the owner, or set **Settings → Sharing** to public. `curl https://<app>.streamlit.app/_stcore/health` returns `200` when the server is up. |
| Sign-in loops after adding `[auth]` secrets | `redirect_uri` must exactly match `https://<app>.streamlit.app/oauth2callback` and be registered with the OIDC provider. |

## 🔐 Credentials and Provenance

- `.env`, `chroma_db/`, and uploaded files are excluded from version control.
- No API key is required for the default configuration, and none is committed.
- The CMRIT handbook and VIT curriculum were supplied with the assignment and
  are included unchanged in `sample_documents/`.
- The six circulars are synthetic and generated by
  `scripts/generate_sample_documents.py`.

Add a license before redistributing the application or the bundled documents.
