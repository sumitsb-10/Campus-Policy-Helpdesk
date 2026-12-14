"""Hosted Streamlit UI for the Campus Policy Helpdesk.

This is the deployment entrypoint for Streamlit Community Cloud:

    streamlit run streamlit_app.py

It runs the same Query -> Policy -> Review pipeline as the FastAPI app. The only
difference is the storage backend: the hosted app keeps its index in memory
(``MemoryVectorStore``) instead of ChromaDB, because Streamlit runs a single
Python process and its filesystem is ephemeral.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT_DIR / "sample_documents"

st.set_page_config(
    page_title="Campus Policy Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from agents.orchestrator import HelpdeskOrchestrator  # noqa: E402
from agents.reviewer_demo import run_reviewer_check  # noqa: E402
from auth import auth_configured, resolve_owner  # noqa: E402
from config import settings  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from rag.ingest import ingest_pdf, sanitize_doc_name  # noqa: E402
from rag.memory_store import MemoryVectorStore  # noqa: E402
from rag.store_base import BaseChunkStore  # noqa: E402
from rag.supabase_store import SupabaseVectorStore, choose_backend  # noqa: E402

DEMO_SCENARIOS = [
    {
        "id": "attendance_conflict",
        "label": "Conflicting attendance circulars",
        "query": "What is the minimum attendance required for final-year students?",
        "expected": "Conflict detected and escalated",
    },
    {
        "id": "unanswerable",
        "label": "Unanswerable: hostel late fee",
        "query": "What is the penalty for late payment of hostel fees?",
        "expected": "Insufficient evidence, 0 citations",
    },
    {
        "id": "reviewer_correction",
        "label": "Reviewer catches a hallucination",
        "query": "Show how the reviewer handles an unsupported claim.",
        "expected": "Fabricated Rs. 500 fine removed",
    },
    {
        "id": "scholarship",
        "label": "Scholarship deadline",
        "query": "When is the deadline to apply for the merit scholarship?",
        "expected": "Verified answer with citations",
    },
    {
        "id": "library",
        "label": "Library timings and late fee",
        "query": "What are the library timings and the late fee for books?",
        "expected": "Verified answer with citations",
    },
    {
        "id": "exams",
        "label": "Exam revaluation",
        "query": "What is the revaluation window and fee for an exam?",
        "expected": "Verified answer with citations",
    },
]

VERDICT_META = {
    "verified": ("Verified", "#067647", "#ecfdf3", "✅"),
    "corrected": ("Corrected by reviewer", "#b54708", "#fffaeb", "🛠️"),
    "conflict": ("Conflict — human review required", "#b42318", "#fef3f2", "⚠️"),
    "insufficient_evidence": (
        "Insufficient evidence — human review required",
        "#b42318",
        "#fef3f2",
        "🚫",
    ),
}

AGENT_ICONS = {"Query Agent": "🔎", "Policy Agent": "📄", "Review Agent": "🛡️"}

MAX_UPLOAD_MB = int(getattr(settings, "MAX_UPLOAD_MB", 25))


@dataclass
class Runtime:
    store: BaseChunkStore
    orchestrator: HelpdeskOrchestrator
    llm: LLMClient
    owner: str = "default"


# --------------------------------------------------------------------------- setup
def streamlit_secrets():
    """Return Streamlit secrets, or ``None`` when none are configured."""
    try:
        return st.secrets
    except Exception:  # no secrets.toml configured (normal for local runs)
        return None


def current_owner() -> str | None:
    """Resolve the tenant for this session.

    Returns ``None`` when an identity provider is configured but the visitor has
    not signed in yet; the caller then renders the sign-in screen.
    """
    configured = auth_configured(streamlit_secrets())
    email = None
    if configured:
        user = getattr(st, "user", None)
        if user is not None and getattr(user, "is_logged_in", False):
            email = getattr(user, "email", None)
    return resolve_owner(email, configured=configured)


def require_login() -> None:
    """Render the sign-in screen for a deployment with OIDC configured."""
    st.title("Campus Policy Helpdesk")
    st.markdown(
        "Sign in to upload your college handbook or circulars and ask questions "
        "about **your own** documents. Each account gets a private index."
    )
    if hasattr(st, "login"):
        if st.button("Sign in with your college account", type="primary"):
            st.login()
    else:  # pragma: no cover - only on obsolete Streamlit versions
        st.error(
            "This deployment requires Streamlit 1.42 or newer for sign-in. "
            "Run `pip install -r requirements.txt`."
        )
    st.stop()


def apply_streamlit_secrets() -> None:
    """Let Streamlit Cloud secrets override the .env-based settings."""
    try:
        secrets = st.secrets
    except Exception:  # no secrets.toml configured (normal for local runs)
        return
    casts = {
        "LLM_PROVIDER": str,
        "OPENAI_API_KEY": str,
        "OPENAI_MODEL": str,
        "OLLAMA_BASE_URL": str,
        "OLLAMA_MODEL": str,
        "TOP_K": int,
        "SUPABASE_URL": str,
        "SUPABASE_SERVICE_KEY": str,
    }
    for key, cast in casts.items():
        try:
            if key in secrets and secrets[key] not in (None, ""):
                setattr(settings, key, cast(secrets[key]))
        except Exception:  # malformed secret: keep the working default
            continue


def build_store(owner: str):
    """Use Supabase when configured, otherwise the in-memory index."""
    if choose_backend(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY) == "supabase":
        try:
            return SupabaseVectorStore(owner=owner)
        except Exception as exc:  # credentials wrong or schema not applied
            st.warning(
                f"Supabase is configured but unavailable ({exc}). "
                "Falling back to a temporary in-memory index."
            )
    return MemoryVectorStore(owner=owner)


@st.cache_resource(show_spinner=False)
def get_runtime(owner: str = "default") -> Runtime:
    """Build one index and orchestrator per tenant, cached for the process."""
    store = build_store(owner)
    llm = LLMClient()
    orchestrator = HelpdeskOrchestrator(store, top_k=settings.TOP_K, llm=llm)

    if store.count() == 0 and SAMPLE_DIR.exists():
        with st.spinner("Indexing the bundled handbook and circulars…"):
            for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
                try:
                    ingest_pdf(pdf, pdf.stem, store)
                except Exception as exc:  # a single bad PDF must not break the app
                    st.warning(f"Could not index {pdf.name}: {exc}")
    return Runtime(store=store, orchestrator=orchestrator, llm=llm, owner=owner)


def run_query(runtime: Runtime, query: str) -> None:
    with st.spinner("Query Agent → Policy Agent → Review Agent…"):
        result = runtime.orchestrator.answer(query)
    st.session_state["result"] = result.to_dict()
    st.session_state["result_query"] = query


def evaluate_scenario(runtime: Runtime, scenario: dict) -> dict:
    """Run one demo scenario; the correction demo uses the seeded draft."""
    if scenario["id"] == "reviewer_correction":
        return run_reviewer_check(runtime.orchestrator)["result"]
    return runtime.orchestrator.answer(scenario["query"]).to_dict()


def run_scenario(runtime: Runtime, scenario: dict) -> None:
    with st.spinner(f"Running: {scenario['label']}…"):
        result = evaluate_scenario(runtime, scenario)
    st.session_state["result"] = result
    st.session_state["result_query"] = scenario["query"]


# --------------------------------------------------------------------------- widgets
def verdict_banner(result: dict) -> None:
    label, colour, background, icon = VERDICT_META.get(
        result["verdict"], (result["verdict"], "#344054", "#f4f6fb", "ℹ️")
    )
    review = (
        "Escalated to a human reviewer."
        if result["needs_human_review"]
        else "Safe to release without human review."
    )
    st.markdown(
        f"""
        <div style="border:1px solid {colour}33;background:{background};border-radius:12px;
                    padding:14px 18px;margin:6px 0 14px 0;">
          <div style="color:{colour};font-weight:700;font-size:1.02rem;">{icon} {label}</div>
          <div style="color:#475467;font-size:0.88rem;margin-top:2px;">{review}
            · confidence {result['confidence']:.0%}
            · {len(result['citations'])} citation(s)
            · {result['elapsed_ms']} ms
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer(result: dict) -> None:
    verdict_banner(result)
    if result.get("simulated"):
        st.info(
            "🧪 **Seeded demonstration.** "
            + result.get("demo_note", "The draft was deliberately seeded.")
        )
    st.markdown("### Answer")
    st.markdown(result["answer"] or "_No answer was produced._")

    if result.get("corrections"):
        st.markdown("#### Reviewer corrections")
        for correction in result["corrections"]:
            st.warning(correction)

    st.markdown("#### Citations")
    if not result["citations"]:
        st.info(
            "No citation was released. The helpdesk escalates rather than inventing a source."
        )
    for index, citation in enumerate(result["citations"], start=1):
        with st.expander(
            f"[{index}] {citation['doc_name']} · page {citation['page']}", expanded=index == 1
        ):
            st.write(citation.get("text") or "No excerpt stored for this citation.")

    if result.get("conflicts"):
        st.markdown("#### Conflicting evidence")
        for conflict in result["conflicts"]:
            st.error(f"**{conflict['topic']}** — {conflict['summary']}")
            st.dataframe(
                [
                    {
                        "Document": value["doc_name"],
                        "Page": value["page"],
                        "Rule stated": value["value"],
                    }
                    for value in conflict["values"]
                ],
                hide_index=True,
                use_container_width=True,
            )
            for value in conflict["values"]:
                with st.expander(f"{value['doc_name']} · page {value['page']} — excerpt"):
                    st.write(value["excerpt"])

    with st.expander("How this answer was checked"):
        if result.get("checks"):
            st.dataframe(
                [
                    {
                        "Check": check.get("name", ""),
                        "Result": check.get("status", ""),
                        "Detail": check.get("detail", ""),
                    }
                    for check in result["checks"]
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.write("No individual checks were recorded for this response.")
        for note in result.get("review_notes", []):
            st.caption(f"• {note}")


def render_trace(trace: list[dict]) -> None:
    st.markdown("### Agent collaboration")
    st.caption(
        "LangGraph StateGraph · Query Agent → Policy Agent → Review Agent, "
        "with every handoff recorded."
    )
    if not trace:
        st.write("No trace recorded.")
        return
    columns = st.columns(len(trace))
    for column, step in zip(columns, trace, strict=False):
        with column:
            with st.container(border=True):
                icon = AGENT_ICONS.get(step["agent"], "🤖")
                st.markdown(f"**{icon} {step['agent']}**")
                st.caption(step["role"])
                st.markdown(f"`{step['status']}` · {step['duration_ms']} ms")
                st.write(step["summary"])
                with st.expander("Details"):
                    st.json(step.get("details", {}))


def sidebar(runtime: Runtime) -> None:
    store = runtime.store
    with st.sidebar:
        st.title("🎓 Policy Helpdesk")
        st.caption("Multi-agent RAG over college handbooks and circulars.")

        if auth_configured(streamlit_secrets()):
            email = getattr(getattr(st, "user", None), "email", None) or runtime.owner
            st.caption(f"Signed in as **{email}**")
            if st.button("Sign out", use_container_width=True):
                if hasattr(st, "logout"):
                    st.logout()
                st.rerun()
        else:
            st.caption(
                f"Demo workspace · no sign-in required · tenant `{runtime.owner}`"
            )

        documents = store.documents_summary()
        st.metric("Indexed chunks", store.count())
        backend = "Supabase" if isinstance(store, SupabaseVectorStore) else "in-memory"
        st.caption(
            f"{len(documents)} document(s) · {backend} index · "
            f"embeddings `{settings.EMBEDDING_MODEL}` · {runtime.llm.label}"
        )

        st.divider()
        st.subheader("Add documents")
        uploads = st.file_uploader(
            "Upload PDF handbooks or circulars",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Up to {MAX_UPLOAD_MB} MB per file.",
        )
        if uploads and st.button("Index uploaded PDFs", type="primary", use_container_width=True):
            added, failed = [], []
            for uploaded in uploads:
                data = uploaded.getvalue()
                if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                    failed.append(f"{uploaded.name}: larger than {MAX_UPLOAD_MB} MB")
                    continue
                if not data.startswith(b"%PDF"):
                    failed.append(f"{uploaded.name}: not a valid PDF")
                    continue
                try:
                    info = ingest_pdf(data, sanitize_doc_name(uploaded.name), store)
                    added.append(f"{info['doc_name']} ({info['chunks']} chunks)")
                except Exception as exc:
                    failed.append(f"{uploaded.name}: {exc}")
            for message in added:
                st.success(f"Indexed {message}")
            for message in failed:
                st.error(message)
            if added:
                st.rerun()

        st.divider()
        st.subheader("Document library")
        if not documents:
            st.caption("No documents indexed yet.")
        for document in documents:
            with st.container(border=True):
                st.markdown(f"**{document['doc_name']}**")
                st.caption(
                    f"{document['chunks']} chunks · {document['pages']} pages · "
                    + (", ".join(document["domains"]) or "general")
                )
                if st.button(
                    "Remove",
                    key=f"remove-{document['doc_name']}",
                    use_container_width=True,
                ):
                    store.delete_document(document["doc_name"])
                    st.rerun()

        st.divider()
        if st.button("Reload sample corpus", use_container_width=True):
            store.clear()
            for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
                try:
                    ingest_pdf(pdf, pdf.stem, store)
                except Exception as exc:
                    st.warning(f"Could not index {pdf.name}: {exc}")
            st.rerun()

        st.caption(
            "Configuration: set `LLM_PROVIDER=openai` (or `ollama`) plus credentials "
            "in Streamlit secrets to enable fluent drafting. The default offline "
            "mode is fully functional and needs no API key."
        )


# --------------------------------------------------------------------------- page
def main() -> None:
    apply_streamlit_secrets()
    owner = current_owner()
    if owner is None:
        require_login()
    assert owner is not None  # require_login() stops the script
    runtime = get_runtime(owner)
    sidebar(runtime)

    st.title("Campus Policy Helpdesk")
    st.markdown(
        "Ask a question about college handbooks and circulars. Every answer is "
        "either **cited to a document and page** or **escalated to a human** — "
        "the reviewer never releases an unsupported claim."
    )

    with st.form("ask", clear_on_submit=False):
        query = st.text_area(
            "Your policy question",
            value=st.session_state.get("result_query", ""),
            placeholder="e.g. When is the deadline to apply for the merit scholarship?",
            height=90,
        )
        submitted = st.form_submit_button("Ask the helpdesk", type="primary")

    if submitted:
        if len(query.strip()) < 2:
            st.warning("Please enter a question.")
        else:
            run_query(runtime, query.strip())

    st.caption("Try one of the demo questions:")
    scenario_columns = st.columns(3)
    for index, scenario in enumerate(DEMO_SCENARIOS):
        with scenario_columns[index % 3]:
            if st.button(scenario["label"], key=f"scenario-{scenario['id']}", use_container_width=True):
                run_scenario(runtime, scenario)
                st.session_state["clicked_scenario"] = scenario["id"]

    if st.session_state.get("result"):
        st.divider()
        render_answer(st.session_state["result"])
        render_trace(st.session_state["result"].get("trace", []))

    st.divider()
    st.markdown("### Demonstration evidence")
    st.caption(
        "Run every scenario in the assignment brief and inspect the verdicts, citations, "
        "conflict detection, and reviewer correction in one pass."
    )
    if st.button("Run the full demo suite", use_container_width=True):
        rows, failures = [], []
        progress = st.progress(0.0, text="Running scenarios…")
        for index, scenario in enumerate(DEMO_SCENARIOS, start=1):
            try:
                result = evaluate_scenario(runtime, scenario)
                rows.append(
                    {
                        "Scenario": scenario["label"],
                        "Verdict": result["verdict"],
                        "Citations": len(result["citations"]),
                        "Human review": "yes" if result["needs_human_review"] else "no",
                        "ms": result["elapsed_ms"],
                    }
                )
            except Exception as exc:
                failures.append(f"{scenario['label']}: {exc}")
            progress.progress(index / len(DEMO_SCENARIOS), text=scenario["label"])
        progress.empty()
        st.dataframe(rows, hide_index=True, use_container_width=True)
        for failure in failures:
            st.error(failure)
        st.success(
            "Demonstrated: grounded citations, conflict escalation, an unanswerable "
            "question, and the reviewer correction path."
        )

    st.divider()
    st.caption(
        "Campus Policy Helpdesk · Query → Policy → Review · "
        "source code and Docker packaging in the GitHub repository."
    )


if __name__ == "__main__":
    main()
