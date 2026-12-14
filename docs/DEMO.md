# Demo evidence

This document records the end-to-end demonstration of the Campus Policy
Helpdesk. Every result below was produced by the running FastAPI application and
captured through its public HTTP API by `scripts/run_demo.py`.

- **Run date:** 2026-12-12 (UTC)
- **Mode:** `LLM_PROVIDER=offline` — no API key, no external model
- **Embedding:** `hashed-tf-v1`
- **Orchestration:** LangGraph `StateGraph` (Query → Policy → Review)
- **Corpus:** 8 bundled PDFs, 728 indexed chunks (clean sample index)
- **Full transcript:** [`docs/demo/transcript.md`](demo/transcript.md)
- **Raw responses:** [`docs/demo/`](demo/) (`summary.json` plus one JSON file per scenario)

## Scenario matrix

| # | Scenario | Question | Verdict | Human review | Citations |
|---|----------|----------|---------|--------------|-----------|
| 1 | Library timings and late fee | What are the library timings and the late fee for books? | `verified` | No | 2 |
| 2 | Merit scholarship deadline | When is the deadline to apply for the merit scholarship? | `verified` | No | 2 |
| 3 | Examination revaluation | What is the revaluation window and fee for an exam? | `verified` | No | 2 |
| 4 | Conflicting attendance circulars | What is the minimum attendance required for final-year students? | `conflict` | **Yes** | 3 |
| 5 | Unanswerable hostel fee | What is the penalty for late payment of hostel fees? | `insufficient_evidence` | **Yes** | 0 |
| 6 | Reviewer correction (seeded) | What is the minimum attendance requirement? | `corrected` | No | 1 |

## 1–3. Verified answers with citations

The three answerable scenarios were released as `verified` with two citations
each. The answer text is extractive — it quotes or closely paraphrases the
retrieved passages — so the reviewer can check every sentence against a source.

### Library timings and late fee

> • A late fee of Rs. 2 per book per day will be charged after the due date, subject to a maximum of Rs. 200 per book. [1]
> • The Central Library will function from 8:00 AM to 9:00 PM on Monday to Friday and from 9:00 AM to 5:00 PM on Saturday. [1]
> • Undergraduate students may borrow up to four books at a time for a period of fourteen days. [1]

Citations:

1. `Circular_Library_Access_2025`, page 1
2. `CMRIT_Information_Handbook_2024-25`, page 39

Reviewer checks: citation validation passed, all 5 claims grounded, numeric
consistency passed, 100% evidence coverage, no conflict.

### Merit scholarship deadline

> • Merit scholarship applications are due 15 November 2025. [1]
> • Applications for the National Scholarship Portal (NSP) scheme for SC, ST, BC, and EBC students for the academic year 2025-26 must be submitted online by 31 October 2025. [1]
> • The institutional merit scholarship is available to the top 5% of each branch with a CGPA of at least 8.5. [1]

Citations:

1. `Circular_Scholarship_Deadlines_2025`, page 1
2. `CMRIT_Information_Handbook_2024-25`, page 39

Reviewer checks: citation validation passed, all 5 claims grounded, numeric
consistency passed, 100% evidence coverage, no conflict.

### Examination revaluation

> • The fee is Rs. 500 per subject for revaluation and Rs. 200 per subject for re-totalling. [1]
> • Students may apply for revaluation or re-totalling within seven working days from the date of publication of results. [1]
> • Revaluation is not permitted for practical examinations, internal assessments, or project viva. [1]

Citations:

1. `Circular_Examination_Revaluation_2025`, page 1
2. `CMRIT_Information_Handbook_2024-25`, page 41

Reviewer checks: citation validation passed, all 5 claims grounded, numeric
consistency passed, 100% evidence coverage, no conflict.

## 4. Conflicting circulars — escalated, not silently resolved

**Question:** What is the minimum attendance required for final-year students?

The corpus deliberately contains two circulars that disagree:

| Rule | Source | What it says |
|------|--------|--------------|
| 75% | `CMRIT_Information_Handbook_2024-25`, p. 41 | "A minimum of 75% of Attendance is mandatory" |
| 75% / 65% floor | `Circular_Attendance_Mandatory_August_2025`, p. 1 | The 75% rule "remains in force for all students, including final-year students"; attendance below 65% is never condoned |
| 70% | `Circular_Attendance_Relaxation_July_2025`, p. 1 | Final-year B.Tech students may be permitted 70% during placement season |

The Policy Agent retrieved and cited both sides. The Review Agent detected a
high-severity conflict and returned:

- **Verdict:** `conflict`
- **Human review:** `true`
- **Conflicts:** 1 — "3 documents state different rules for minimum attendance requirement. A human should confirm which policy currently applies."
- **Reviewer note:** "Conflicting policies were found in the uploaded documents. The answer shows both sides, but a human must decide which rule applies."

The released answer includes both circulars with their citations and ends with:

> ⚠ Conflicting evidence: the documents state different rules on this topic. Please treat this answer as provisional and obtain human confirmation.

The UI renders the conflicting values side by side, each with its document,
page, and excerpt, so a human reviewer can adjudicate rather than guess. Raw
evidence: [`conflict_attendance.json`](demo/conflict_attendance.json).

## 5. Unanswerable enquiry — no policy invented

**Question:** What is the penalty for late payment of hostel fees?

No document states a hostel late-payment penalty. The hostel circular covers
leave, curfew, visitors, and mess timings only. The result:

- **Verdict:** `insufficient_evidence`
- **Human review:** `true`
- **Citations:** 0 (the reviewer refused to release an unsupported answer)
- **Confidence:** 0.20

Released answer:

> I don't have enough evidence in the uploaded documents to answer this reliably. The closest passages do not address the question directly, so this enquiry has been escalated for human review rather than answered with a guess.

Reviewer notes:

- "The indexed documents do not contain enough evidence to answer this question reliably."
- "Question terms not covered by evidence: hostel, payment."
- "Escalated for human review; no policy was invented."

The evidence-coverage check reports 60% headline term coverage, but still fails:
the reviewer also requires a **single grounded statement** that connects the
question's subjects (`hostel` and `fees`). The retrieved passages discuss hostel
rules and generic late fees separately, but no supported statement links a
hostel fine to a late payment, so 60% coverage is not enough. This prevents an
unrelated late-fee sentence from being presented as a hostel policy. Raw
evidence: [`unanswerable_hostel_fee.json`](demo/unanswerable_hostel_fee.json).

## 6. Reviewer correction — fabricated claim removed

The default Policy Agent is extractive and cannot normally invent a fine. To
demonstrate the review gate itself, `POST /api/demo/reviewer-check` runs the
**real Review Agent** over a deliberately seeded draft:

- Supported claim: "A minimum of 75% attendance is mandatory for all students."
- Fabricated claim: "Students with attendance below 75% must pay a late fine of Rs. 500 per day."

The reviewer split the draft into claims, checked each against the cited
handbook/circular passage, and removed the fabricated fine. The released answer
contains only the supported claim:

> • A minimum of 75% attendance is mandatory for all students. [1]

- **Verdict:** `corrected`
- **Corrections:** "Removed unsupported statement: 'Students with attendance below 75% must pay a late fine of Rs. 500 per day.'"
- **Human review:** `false` — the corrected answer is fully grounded
- **Citation:** `Circular_Attendance_Mandatory_August_2025`, page 1

The API marks this run as `"simulated": true` and includes a `demo_note`, and the
UI shows a "Seeded draft" badge so the demonstration is not mistaken for a real
model hallucination. Raw evidence:
[`reviewer_correction.json`](demo/reviewer_correction.json).

## Agent handoffs

The conflict scenario shows all three agents in sequence:

| Step | Agent | Status | Summary |
|------|-------|--------|---------|
| 1 | Query Agent | `completed` | Classified the request as `attendance` (confidence 0.76). |
| 2 | Policy Agent | `completed` | Retrieved 8 passages and drafted an answer from 3 cited passages (extractive mode). |
| 3 | Review Agent | `escalated` | Conflicting documents detected; escalated for human review. |

The unanswerable scenario:

| Step | Agent | Status | Summary |
|------|-------|--------|---------|
| 1 | Query Agent | `completed` | Classified the request as `fees` (confidence 0.73). |
| 2 | Policy Agent | `completed` | Retrieved 8 passages and drafted an answer from 3 cited passages (extractive mode). |
| 3 | Review Agent | `escalated` | Insufficient evidence; escalated for human review. |

The correction demo:

| Step | Agent | Status | Summary |
|------|-------|--------|---------|
| 1 | Query Agent | `completed` | Classified the request as `attendance` (confidence 0.92). |
| 2 | Policy Agent | `warning` | Produced a seeded draft containing one fabricated fine; the reviewer must catch it. |
| 3 | Review Agent | `corrected` | Removed 1 unsupported statement and released only grounded claims. |

## Review checks

Every result carries the reviewer's checks, which are also shown in the UI:

| Check | What it verifies |
|-------|------------------|
| Citation validation | Every citation maps to a retrieved passage. |
| Claim grounding | Each answer sentence is supported by its cited passage. |
| Numeric consistency | Percentages, dates, and amounts appear in the cited text near the same rule terms. |
| Evidence coverage | The answer covers the question's key terms, and one statement connects a multi-subject request. |
| Conflict scan | Matching passages do not state contradictory rules. |

## Reproduce this evidence

```powershell
# From the repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start the API (first run indexes sample_documents/)
uvicorn api.app:app --host 127.0.0.1 --port 8000

# In a second terminal, replay the demo against the live server
python scripts/run_demo.py
```

The script waits for the API, loads the sample corpus if the index is empty, runs
all six scenarios, and rewrites `docs/demo/`. It uses only public HTTP endpoints,
so the evidence matches what a browser user sees.

On macOS/Linux, activate with `source .venv/bin/activate`.

## Automated evaluation

The transcript above is a hand-run demo. [`EVAL.md`](EVAL.md) is the automated
counterpart: `scripts/report_eval.py` runs eight golden questions through the
same LangGraph pipeline and prints a verdict/citation table.

```bash
python scripts/report_eval.py          # print the report
python scripts/report_eval.py --write  # also update docs/EVAL.md
```

`tests/test_eval.py` enforces the same expectations in CI: expected verdict,
top citation document and page, human-review flag, zero citations for the
unanswerable question, and the seeded fabrication removed.

## Evidence index

| File | Contents |
|------|----------|
| [`transcript.md`](demo/transcript.md) | Human-readable transcript of all six scenarios |
| [`summary.json`](demo/summary.json) | Corpus metadata and verdict matrix |
| [`verified_library.json`](demo/verified_library.json) | Full API response for the library answer |
| [`verified_scholarship.json`](demo/verified_scholarship.json) | Full API response for the scholarship answer |
| [`verified_exams.json`](demo/verified_exams.json) | Full API response for the revaluation answer |
| [`conflict_attendance.json`](demo/conflict_attendance.json) | Full API response with conflict details |
| [`unanswerable_hostel_fee.json`](demo/unanswerable_hostel_fee.json) | Full API response showing refusal and escalation |
| [`reviewer_correction.json`](demo/reviewer_correction.json) | Seeded-draft correction with the removed claim |

## Notes on confidence

Confidence values in this offline configuration (roughly 0.20–0.47) reflect
retrieval and grounding signals, not a probability that the answer is true. They
are useful for ranking and for spotting weak evidence; the verdict and citations
are the authoritative signals. A verified answer with modest confidence can
still be fully grounded, as the library and scholarship examples show.

## Streamlit deployment evidence

**Live app:** <https://quadquery.streamlit.app/>

The hosted Streamlit app (`streamlit_app.py`) runs the same orchestrator, agents,
retriever, and embeddings as the FastAPI app, with an in-memory store instead of
ChromaDB. The same six scenarios are available from the **Run the full demo
suite** button, which prints a verdict table with citation counts and human-review
flags, and each individual answer renders its citations, conflicts, corrections
and the three-agent trace. The correction scenario calls the shared
`agents/reviewer_demo.py` helper, so it exercises the real Review Agent over the
same seeded draft as `/api/demo/reviewer-check`.

Verification performed here:

- `streamlit run streamlit_app.py` served the app on `127.0.0.1:8501`
  (`/_stcore/health` → `ok`) and indexed the bundled corpus on first load
  (8 documents, 728 chunks).
- `tests/test_streamlit_app.py` drives the real script headlessly with
  `streamlit.testing.v1.AppTest`, submits the scholarship question, and asserts
  that "15 November 2025" and the `Circular_Scholarship_Deadlines_2025` citation
  are rendered.
- `.github/workflows/streamlit.yml` installs only `requirements.txt` (proving the
  hosted dependency set is complete) and reruns that test on every push.
