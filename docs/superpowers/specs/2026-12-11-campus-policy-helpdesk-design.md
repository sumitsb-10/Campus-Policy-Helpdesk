# Campus Policy Helpdesk - Design Document

## Intent and Why

Build a multi-agent RAG application that allows users to upload college handbooks/circulars (PDFs) and ask policy questions. The system uses three specialized agents:
1. **Query Agent** - Identifies the user's request type and routes to appropriate policy domain
2. **Policy Agent** - Retrieves relevant passages from uploaded documents and interprets rules
3. **Review Agent** - Validates answers against citations, detects conflicts/unsupported claims

The system demonstrates:
- Multi-agent collaboration with result passing
- RAG pipeline with document retrieval and citation tracking
- Handling conflicting information between documents
- Graceful handling of unanswerable queries

## Goals

1. **Upload & Index**: Users can upload PDF documents (handbooks, circulars, curricula)
2. **Query Processing**: Natural language questions about attendance, exams, library, scholarships, etc.
3. **Agent Collaboration**: Three agents work in sequence with structured handoffs
4. **Citation Tracking**: Every answer includes source document + page/section references
5. **Conflict Detection**: When documents contradict, the Review Agent flags it
6. **Unanswerable Detection**: When no evidence exists, system requests human review
7. **Web Interface**: FastAPI backend + HTML/JS frontend for upload and chat

## Non-Goals

- User authentication/accounts (single-user demo)
- Real-time collaborative editing
- Document versioning/history
- OCR for scanned PDFs (text-based PDFs only)
- Multi-language support

## Constraints

- Python 3.11+
- FastAPI for backend
- LangGraph for multi-agent orchestration
- ChromaDB for vector storage (local, no external dependencies)
- OpenAI-compatible LLM (configurable: OpenAI, Ollama, etc.)
- Streamlit for the hosted deployment (in-memory store, same agents)
- Docker for deployment

## Approaches Considered

### Approach 1: LangGraph StateGraph (Selected)
- **Pros**: Explicit typed state, inspectable nodes/edges, deterministic and testable, no LLM required to run the graph
- **Cons**: More wiring than a plain function call
- **Why chosen**: The brief requires a multi-agent framework, and the three agents are deterministic typed steps, so a compiled `StateGraph` maps onto them directly without adding an LLM dependency

### Approach 2: CrewAI
- **Pros**: Built-in role-based agents, task delegation, easy to define agent personas
- **Cons**: Pushes toward prompt-driven agents, which would require an LLM for every handoff and weaken offline determinism
- **Why not**: The pipeline is designed to run fully offline with deterministic review

### Approach 3: Custom Agent Framework
- **Pros**: Full control
- **Cons**: Reinventing the wheel, more maintenance, and no framework to show the rubric
- **Why not**: Superseded by the LangGraph graph, which keeps the same agent functions

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Query      │────▶│  Policy     │────▶│  Review     │
│  Agent      │     │  Agent      │     │  Agent      │
└─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │
       ▼                   ▼                   ▼
  Identify domain    Retrieve +          Validate citations,
  (attendance,       interpret rules     detect conflicts,
   exams, etc.)      from vector DB      request human review
```

### Data Flow
1. User uploads PDFs → Text extraction → Chunking → Embedding → ChromaDB
2. User asks question → Query Agent classifies domain
3. Policy Agent retrieves top-k chunks from ChromaDB for that domain
4. Policy Agent generates answer with citations
5. Review Agent checks: citations exist? conflicts? answerable?
6. Response returned to user with citations, conflicts, or "needs human review"

## Components

### Backend (FastAPI)
- `main.py` - FastAPI app, routes
- `models.py` - Pydantic models for requests/responses
- `agents/` - Agent definitions
  - `query_agent.py` - Query classification
  - `policy_agent.py` - RAG retrieval + answer generation
  - `review_agent.py` - Citation validation, conflict detection
- `rag/` - RAG pipeline
  - `document_processor.py` - PDF extraction, chunking
  - `vector_store.py` - ChromaDB wrapper
  - `retriever.py` - Semantic search
- `config.py` - Settings (LLM, paths, chunk sizes)

### Frontend (HTML/JS)
- `static/index.html` - Single page app
- `static/app.js` - Chat interface, file upload
- `static/styles.css` - Styling

### Deployment
- `Dockerfile` - Multi-stage build
- `docker-compose.yml` - Orchestration
- `.env.example` - Environment template

## Configuration

```env
# LLM (choose one)
LLM_PROVIDER=openai  # or ollama
OPENAI_API_KEY=sk-...
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1

# Vector DB
CHROMA_PERSIST_DIR=./chroma_db

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
```

## Review Focus (Failure Modes to Test)

| Input/Condition | Expected Behavior |
|-----------------|-------------------|
| Query about topic not in any document | Review Agent flags "insufficient evidence", requests human review |
| Two uploaded docs contradict (e.g., different attendance %) | Review Agent detects conflict, presents both citations |
| Query spans multiple domains (attendance + exams) | Query Agent identifies primary domain or splits |
| Uploaded PDF is scanned/image-only (no text) | Graceful error: "PDF appears to be scanned, OCR not supported" |
| Very long query exceeding context | Chunking handles it; retriever finds relevant pieces |

---

*Design approved. Proceeding to implementation plan.*