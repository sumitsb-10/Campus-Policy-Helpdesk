"use strict";

const state = {
  documents: [],
  totalChunks: 0,
  health: null,
  scenarios: [],
  busy: false,
  loadingSamples: false,
};

const els = {};

const VERDICTS = {
  verified: { label: "Verified", icon: "check" },
  corrected: { label: "Corrected by reviewer", icon: "pencil" },
  conflict: { label: "Conflict — human review", icon: "alert" },
  insufficient_evidence: { label: "Insufficient evidence — human review", icon: "flag" },
};

const STATUS_LABELS = {
  completed: "completed",
  verified: "verified",
  corrected: "corrected",
  warning: "warning",
  escalated: "escalated",
};

const ICONS = {
  check: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3 8.5 3 3 7-7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  pencil: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3 13 1-3.5L11.5 2 14 4.5 6.5 12 3 13Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>',
  alert: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 2 15 14H1L8 2Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.5V9m0 2.4v.1" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
  flag: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4 14V2.5m0 0c2-1.3 4.7 1.2 8 0v6c-3.3 1.2-6-1.3-8 0" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  file: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4 1.5h5l3 3v10H4v-13Z" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M9 1.5v3.5h3.5M6 8h4M6 10.5h4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>',
  trash: '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M2.5 4.5h11M6 2h4m-6 2.5.5 9h7l.5-9M6.5 6.5v5m3-5v5" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  spark: '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
  route: '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="6" cy="18" r="2.5" stroke="currentColor" stroke-width="1.7"/><circle cx="18" cy="6" r="2.5" stroke="currentColor" stroke-width="1.7"/><path d="M8 16c5-1 3-7 8-8" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
};

document.addEventListener("DOMContentLoaded", init);

function init() {
  Object.assign(els, {
    chat: document.getElementById("chat"),
    form: document.getElementById("query-form"),
    input: document.getElementById("query-input"),
    send: document.getElementById("send-button"),
    docList: document.getElementById("document-list"),
    docCount: document.getElementById("doc-count"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    uploadStatus: document.getElementById("upload-status"),
    loadSamples: document.getElementById("load-samples"),
    resetIndex: document.getElementById("reset-index"),
    newChat: document.getElementById("new-chat"),
    demoChips: document.getElementById("demo-chips"),
    healthDot: document.getElementById("health-dot"),
    providerLabel: document.getElementById("provider-label"),
    toast: document.getElementById("toast"),
  });

  bindEvents();
  renderWelcome();
  void loadInitialState();
}

function bindEvents() {
  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    void askQuestion(els.input.value);
  });

  els.input.addEventListener("input", resizeInput);
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void askQuestion(els.input.value);
    }
  });

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    void uploadFiles(els.fileInput.files);
    els.fileInput.value = "";
  });

  let dragDepth = 0;
  ["dragenter", "dragover"].forEach((name) => {
    els.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      if (name === "dragenter") dragDepth += 1;
      els.dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    els.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      if (name === "dragleave") dragDepth = Math.max(0, dragDepth - 1);
      if (name === "drop" || dragDepth === 0) {
        dragDepth = 0;
        els.dropzone.classList.remove("is-dragging");
      }
    });
  });
  els.dropzone.addEventListener("drop", (event) => {
    void uploadFiles(event.dataTransfer?.files);
  });

  els.loadSamples.addEventListener("click", () => void loadSamples());
  els.resetIndex.addEventListener("click", () => void resetIndex());
  els.newChat.addEventListener("click", () => {
    renderWelcome();
    els.input.value = "";
    resizeInput();
    els.input.focus();
  });
}

/* ------------------------------------------------------------------ bootstrap */
async function loadInitialState() {
  const [health, documents, scenarios] = await Promise.allSettled([
    api("/api/health"),
    api("/api/documents"),
    api("/api/demo/scenarios"),
  ]);

  if (health.status === "fulfilled") {
    state.health = health.value;
    els.healthDot.classList.add("is-online");
    els.healthDot.classList.remove("is-offline");
    const llm = health.value.llm || {};
    els.providerLabel.textContent = llm.available
      ? `${llm.provider} · ${llm.model || "model"}`
      : "Offline RAG · extractive mode";
    els.providerLabel.title = llm.available
      ? `LLM provider ${llm.provider} is available`
      : "No LLM key configured; deterministic, citation-grounded extraction is used.";
  } else {
    els.healthDot.classList.add("is-offline");
    els.providerLabel.textContent = "API unavailable — start the server";
  }

  if (documents.status === "fulfilled") {
    applyDocuments(documents.value.documents || [], documents.value.total_chunks || 0);
  } else {
    els.docList.innerHTML = '<li class="document-empty">Could not load documents.</li>';
  }

  if (scenarios.status === "fulfilled") {
    state.scenarios = scenarios.value.scenarios || [];
    renderScenarios();
  } else {
    els.demoChips.innerHTML = "";
  }
}

function applyDocuments(documents, totalChunks) {
  state.documents = documents;
  state.totalChunks = totalChunks;
  renderDocuments();
}

async function refreshDocuments() {
  const data = await api("/api/documents");
  applyDocuments(data.documents || [], data.total_chunks || 0);
}

/* --------------------------------------------------------------------- render */
function renderWelcome() {
  els.chat.innerHTML = `
    <section class="welcome">
      <article class="welcome-card">
        <span class="welcome-kicker">Multi-agent RAG</span>
        <h2>Answers you can trace back to the handbook.</h2>
        <p>
          Ask about attendance, library rules, scholarships, examinations, hostel
          policies or fees. Three agents retrieve the relevant passages, draft a cited
          answer, then audit every claim before it reaches you.
        </p>
        <div class="agent-grid">
          <div class="agent-card">
            <div class="agent-card-top"><span class="agent-step">1</span><strong>Query Agent</strong></div>
            <p>Classifies the domain, extracts search terms and routes the request.</p>
          </div>
          <div class="agent-card">
            <div class="agent-card-top"><span class="agent-step">2</span><strong>Policy Agent</strong></div>
            <p>Retrieves passages and drafts an answer with document and page citations.</p>
          </div>
          <div class="agent-card">
            <div class="agent-card-top"><span class="agent-step">3</span><strong>Review Agent</strong></div>
            <p>Grounds each claim, prunes hallucinations and escalates conflicts.</p>
          </div>
        </div>
        <div class="welcome-examples">
          <button class="example-prompt" type="button" data-question="When is the deadline to apply for the merit scholarship?">Scholarship deadline</button>
          <button class="example-prompt" type="button" data-question="What are the library timings and the late fee for books?">Library timings &amp; late fee</button>
          <button class="example-prompt" type="button" data-question="What is the minimum attendance required for final-year students?">Attendance conflict</button>
          <button class="example-prompt" type="button" data-question="What is the penalty for late payment of hostel fees?">Unanswerable enquiry</button>
        </div>
      </article>
    </section>`;

  els.chat.querySelectorAll("[data-question]").forEach((button) => {
    button.addEventListener("click", () => void askQuestion(button.dataset.question || ""));
  });
}

function renderScenarios() {
  els.demoChips.innerHTML = "";
  for (const scenario of state.scenarios) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "demo-chip";
    if (scenario.id.includes("conflict") || scenario.id === "attendance_simple") {
      button.classList.add("is-conflict");
    }
    if (scenario.id === "unanswerable") {
      button.classList.add("is-insufficient");
    }
    button.textContent = scenario.label;
    button.title = scenario.expected || scenario.query;
    button.addEventListener("click", () => {
      if (scenario.id === "reviewer_correction") {
        void runReviewerCorrectionDemo(scenario);
      } else {
        void askQuestion(scenario.query || scenario.label);
      }
    });
    els.demoChips.appendChild(button);
  }
}

function renderDocuments() {
  els.docCount.textContent = `${state.documents.length} ${state.documents.length === 1 ? "file" : "files"}`;
  els.docList.innerHTML = "";

  if (!state.documents.length) {
    const empty = document.createElement("li");
    empty.className = "document-empty";
    empty.textContent =
      "No documents indexed yet. Upload a PDF or load the bundled sample corpus.";
    els.docList.appendChild(empty);
    return;
  }

  for (const doc of state.documents) {
    const item = document.createElement("li");
    item.className = "document-item";

    const icon = document.createElement("span");
    icon.className = "doc-icon";
    icon.innerHTML = ICONS.file;

    const meta = document.createElement("div");
    meta.className = "document-meta";
    const name = document.createElement("span");
    name.className = "document-name";
    name.textContent = doc.doc_name;
    name.title = doc.doc_name;
    const detail = document.createElement("span");
    detail.className = "document-detail";
    const domains = (doc.domains || []).slice(0, 2).join(", ");
    detail.textContent = `${doc.pages || 0} pages · ${doc.chunks || 0} chunks${
      domains ? ` · ${domains}` : ""
    }`;
    meta.append(name, detail);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon-button";
    remove.title = `Remove ${doc.doc_name}`;
    remove.setAttribute("aria-label", `Remove ${doc.doc_name}`);
    remove.innerHTML = ICONS.trash;
    remove.addEventListener("click", () => void deleteDocument(doc.doc_name));

    item.append(icon, meta, remove);
    els.docList.appendChild(item);
  }
}

/* ------------------------------------------------------------------ questions */
async function askQuestion(rawQuestion) {
  const question = String(rawQuestion || "").trim();
  if (!question) return;
  if (state.busy) return;

  if (!state.documents.length) {
    toast("No documents indexed yet. Loading the sample corpus…", "error");
    await loadSamples({ quiet: true });
    if (!state.documents.length) {
      toast("Upload a PDF or load the sample corpus before asking.", "error");
      return;
    }
  }

  state.busy = true;
  setComposerBusy(true);
  els.input.value = "";
  resizeInput();
  appendUserTurn(question);
  const thinking = appendThinking();

  try {
    const data = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: question }),
    });
    thinking.remove();
    appendAnswerTurn(data.result);
  } catch (error) {
    thinking.remove();
    appendErrorTurn(error.message || "The query could not be completed.");
  } finally {
    state.busy = false;
    setComposerBusy(false);
    els.input.focus();
  }
}

async function runReviewerCorrectionDemo(scenario) {
  if (state.busy) return;

  if (!state.documents.length) {
    await loadSamples({ quiet: true });
    if (!state.documents.length) {
      toast("Load the sample corpus or upload a handbook first.", "error");
      return;
    }
  }

  state.busy = true;
  setComposerBusy(true);
  appendUserTurn(scenario.query || "Show how the reviewer handles an unsupported claim.");
  const thinking = appendThinking();

  try {
    const data = await api("/api/demo/reviewer-check", { method: "POST" });
    thinking.remove();
    appendAnswerTurn(data.result);
  } catch (error) {
    thinking.remove();
    appendErrorTurn(error.message || "The reviewer demo could not be completed.");
  } finally {
    state.busy = false;
    setComposerBusy(false);
    els.input.focus();
  }
}

function appendUserTurn(question) {
  const turn = document.createElement("div");
  turn.className = "turn turn-user";
  const bubble = document.createElement("div");
  bubble.className = "user-bubble";
  bubble.textContent = question;
  turn.appendChild(bubble);
  els.chat.appendChild(turn);
  scrollToLatest(turn);
}

function appendThinking() {
  const turn = document.createElement("div");
  turn.className = "turn turn-assistant";
  const avatar = makeAvatar();
  const card = document.createElement("div");
  card.className = "assistant-card thinking-card";
  card.innerHTML = `
    <div class="thinking-title">
      Three agents are reviewing your question
      <span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span>
    </div>
    <div class="thinking-steps">
      <span class="thinking-step is-active">Query Agent · routing</span>
      <span class="thinking-step">Policy Agent · retrieving</span>
      <span class="thinking-step">Review Agent · auditing</span>
    </div>`;
  turn.append(avatar, card);
  els.chat.appendChild(turn);
  scrollToLatest(turn);

  const steps = [...card.querySelectorAll(".thinking-step")];
  let index = 0;
  const timer = window.setInterval(() => {
    index = Math.min(index + 1, steps.length - 1);
    steps.forEach((step, stepIndex) => {
      step.classList.toggle("is-active", stepIndex === index);
    });
  }, 850);

  return {
    element: turn,
    remove() {
      window.clearInterval(timer);
      turn.remove();
    },
  };
}

function appendErrorTurn(message) {
  const turn = document.createElement("div");
  turn.className = "turn turn-assistant";
  const avatar = makeAvatar();
  const card = document.createElement("div");
  card.className = "assistant-card";
  const error = document.createElement("div");
  error.className = "error-card";
  const title = document.createElement("strong");
  title.textContent = "Something went wrong";
  error.append(title, document.createTextNode(message));
  card.appendChild(error);
  turn.append(avatar, card);
  els.chat.appendChild(turn);
  scrollToLatest(turn);
}

function appendAnswerTurn(result) {
  const turn = document.createElement("div");
  turn.className = "turn turn-assistant";
  const avatar = makeAvatar();
  const card = document.createElement("article");
  card.className = "assistant-card";

  const head = document.createElement("div");
  head.className = "answer-head";
  const agentLabel = document.createElement("span");
  agentLabel.className = "agent-label";
  agentLabel.textContent = "Review Agent";
  head.appendChild(agentLabel);
  head.appendChild(makeVerdictBadge(result.verdict));

  if (result.domain) {
    const domainBadge = document.createElement("span");
    domainBadge.className = "badge badge-domain";
    domainBadge.textContent = result.domain;
    domainBadge.title = result.secondary_domains?.length
      ? `Secondary domains: ${result.secondary_domains.join(", ")}`
      : "Detected policy domain";
    head.appendChild(domainBadge);
  }

  if (result.simulated) {
    const demoBadge = document.createElement("span");
    demoBadge.className = "badge badge-domain";
    demoBadge.textContent = "Seeded draft";
    demoBadge.title = "The draft was deliberately seeded for this demonstration.";
    head.appendChild(demoBadge);
  }

  if (result.needs_human_review) {
    const reviewBadge = document.createElement("span");
    reviewBadge.className = "badge badge-review";
    reviewBadge.textContent = "Escalated";
    head.appendChild(reviewBadge);
  }

  const meta = document.createElement("span");
  meta.className = "answer-meta";
  meta.appendChild(makeConfidence(result.confidence));
  const elapsed = document.createElement("span");
  elapsed.textContent = `${result.elapsed_ms ?? 0} ms`;
  meta.appendChild(elapsed);
  head.appendChild(meta);
  card.appendChild(head);

  if (result.demo_note) {
    const note = document.createElement("p");
    note.className = "demo-note";
    note.textContent = result.demo_note;
    card.appendChild(note);
  }

  const body = document.createElement("div");
  body.className = "answer-body";
  renderAnswerText(body, result.answer || "", result.citations || []);
  card.appendChild(body);

  if (result.citations?.length) {
    card.appendChild(sectionLabel(`Sources · ${result.citations.length}`));
    card.appendChild(renderCitations(result.citations));
  } else if (result.verdict === "insufficient_evidence") {
    card.appendChild(sectionLabel("Sources"));
    const note = document.createElement("div");
    note.className = "citation-empty";
    note.textContent =
      "No citation is shown because the reviewer could not substantiate an answer from the indexed documents.";
    card.appendChild(note);
  }

  if (result.conflicts?.length) {
    card.appendChild(sectionLabel("Conflicting evidence"));
    card.appendChild(renderConflicts(result.conflicts));
  }

  if (result.corrections?.length) {
    card.appendChild(sectionLabel("Reviewer corrections"));
    card.appendChild(renderSimpleList(result.corrections, "correction-list"));
  }

  if (result.review_notes?.length) {
    card.appendChild(sectionLabel("Reviewer notes"));
    card.appendChild(renderSimpleList(result.review_notes, "note-list"));
  }

  if (result.trace?.length) {
    card.appendChild(renderTrace(result));
  }

  turn.append(avatar, card);
  els.chat.appendChild(turn);
  scrollToLatest(turn);
}

function makeAvatar() {
  const avatar = document.createElement("div");
  avatar.className = "assistant-avatar";
  avatar.innerHTML = ICONS.route;
  return avatar;
}

function makeVerdictBadge(verdict) {
  const spec = VERDICTS[verdict] || VERDICTS.insufficient_evidence;
  const badge = document.createElement("span");
  const style = verdict === "insufficient_evidence" ? "insufficient" : verdict;
  badge.className = `badge badge-${style || "insufficient"}`;
  badge.innerHTML = ICONS[spec.icon] || ICONS.flag;
  badge.appendChild(document.createTextNode(spec.label));
  return badge;
}

function makeConfidence(value) {
  const percent = Math.max(0, Math.min(100, Math.round((Number(value) || 0) * 100)));
  const wrapper = document.createElement("span");
  wrapper.className = "confidence";
  wrapper.title = `Reviewer confidence: ${percent}%`;
  const label = document.createElement("span");
  label.textContent = "Confidence";
  const track = document.createElement("span");
  track.className = "confidence-track";
  const fill = document.createElement("span");
  fill.className = "confidence-fill";
  fill.style.width = `${percent}%`;
  track.appendChild(fill);
  const amount = document.createElement("span");
  amount.textContent = `${percent}%`;
  wrapper.append(label, track, amount);
  return wrapper;
}

function sectionLabel(text) {
  const label = document.createElement("div");
  label.className = "section-label";
  label.textContent = text;
  return label;
}

function renderAnswerText(container, text, citations) {
  const lines = text.split(/\n+/).map((line) => line.trim()).filter(Boolean);
  for (const line of lines) {
    const bullet = /^[•\-*]\s+/.test(line);
    const isWarning = /^(⚠|conflicting evidence|important:|reviewer note)/i.test(line);
    const element = document.createElement(bullet ? "div" : "p");
    element.className = bullet
      ? "answer-bullet"
      : `answer-note${isWarning ? " is-warning" : ""}`;
    const content = bullet ? line.replace(/^[•\-*]\s+/, "") : line;
    appendTextWithCitations(element, content, citations.length);
    container.appendChild(element);
  }
}

function appendTextWithCitations(parent, text, citationCount) {
  const pattern = /\[(\d+)\]/g;
  let lastIndex = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const index = Number(match[1]);
    if (index >= 1 && index <= citationCount) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "cite-chip";
      chip.textContent = String(index);
      chip.title = `Jump to source ${index}`;
      chip.setAttribute("aria-label", `Jump to source ${index}`);
      chip.addEventListener("click", () => flashCitation(chip, index));
      parent.appendChild(chip);
    } else {
      parent.appendChild(document.createTextNode(match[0]));
    }
    lastIndex = pattern.lastIndex;
  }
  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function flashCitation(chip, index) {
  const card = chip.closest(".turn-assistant")?.querySelector(
    `[data-citation-index="${index}"]`
  );
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("is-flashing");
  window.setTimeout(() => card.classList.remove("is-flashing"), 1600);
}

function renderCitations(citations) {
  const grid = document.createElement("div");
  grid.className = "citation-grid";

  citations.forEach((citation, index) => {
    const card = document.createElement("article");
    card.className = "citation-card";
    card.dataset.citationIndex = String(index + 1);

    const top = document.createElement("div");
    top.className = "citation-top";
    const badge = document.createElement("span");
    badge.className = "citation-index";
    badge.textContent = String(index + 1);
    const doc = document.createElement("span");
    doc.className = "citation-doc";
    doc.textContent = citation.doc_name;
    doc.title = citation.doc_name;
    const page = document.createElement("span");
    page.className = "citation-page";
    page.textContent = `p. ${citation.page}`;
    top.append(badge, doc, page);

    const excerpt = document.createElement("p");
    excerpt.className = "citation-excerpt";
    excerpt.textContent = citation.text || "No excerpt available.";
    card.append(top, excerpt);

    if ((citation.text || "").length > 210) {
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "citation-toggle";
      toggle.textContent = "Show full excerpt";
      toggle.addEventListener("click", () => {
        const expanded = card.classList.toggle("is-expanded");
        toggle.textContent = expanded ? "Show less" : "Show full excerpt";
      });
      card.appendChild(toggle);
    }
    grid.appendChild(card);
  });

  return grid;
}

function renderConflicts(conflicts) {
  const wrapper = document.createElement("div");
  for (const conflict of conflicts) {
    const card = document.createElement("article");
    card.className = "conflict-card";

    const head = document.createElement("div");
    head.className = "conflict-head";
    const title = document.createElement("strong");
    title.textContent = conflict.topic || "Policy conflict";
    const severity = document.createElement("span");
    severity.className = "conflict-severity";
    severity.textContent = conflict.severity || "high";
    head.append(title, severity);

    const summary = document.createElement("p");
    summary.className = "conflict-summary";
    summary.textContent = conflict.summary || "";

    const values = document.createElement("div");
    values.className = "conflict-values";
    for (const value of conflict.values || []) {
      const entry = document.createElement("div");
      entry.className = "conflict-value";
      const top = document.createElement("div");
      top.className = "conflict-value-top";
      const rule = document.createElement("strong");
      rule.textContent = value.value || "—";
      const source = document.createElement("span");
      source.className = "conflict-value-doc";
      source.textContent = `${value.doc_name} · p. ${value.page}`;
      top.append(rule, source);
      const quote = document.createElement("p");
      quote.textContent = value.excerpt || "";
      entry.append(top, quote);
      values.appendChild(entry);
    }

    card.append(head, summary, values);
    wrapper.appendChild(card);
  }
  return wrapper;
}

function renderSimpleList(items, className) {
  const list = document.createElement("ul");
  list.className = className;
  for (const item of items) {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  }
  return list;
}

function renderTrace(result) {
  const details = document.createElement("details");
  details.className = "trace";
  details.open = true;

  const summary = document.createElement("summary");
  const icon = document.createElement("span");
  icon.className = "trace-summary-icon";
  icon.innerHTML = ICONS.spark;
  const label = document.createElement("span");
  label.textContent = "Agent collaboration";
  const meta = document.createElement("span");
  meta.className = "trace-meta";
  meta.textContent = `${result.trace.length} steps · ${result.elapsed_ms ?? 0} ms total`;
  summary.append(icon, label, meta);

  const body = document.createElement("div");
  body.className = "trace-body";
  result.trace.forEach((step, index) => {
    body.appendChild(renderTraceStep(step, index));
  });

  details.append(summary, body);
  return details;
}

function renderTraceStep(step, index) {
  const wrapper = document.createElement("div");
  wrapper.className = `trace-step status-${step.status || "completed"}`;

  const marker = document.createElement("span");
  marker.className = "trace-marker";
  marker.textContent = String(index + 1);

  const content = document.createElement("div");
  content.className = "trace-content";

  const head = document.createElement("div");
  head.className = "trace-head";
  const name = document.createElement("strong");
  name.textContent = step.agent || "Agent";
  const status = document.createElement("span");
  status.className = "trace-status";
  status.textContent = STATUS_LABELS[step.status] || step.status || "";
  const duration = document.createElement("span");
  duration.className = "trace-duration";
  duration.textContent = `${step.duration_ms ?? 0} ms`;
  head.append(name, status, duration);

  const role = document.createElement("p");
  role.className = "trace-role";
  role.textContent = step.role || "";

  const line = document.createElement("p");
  line.className = "trace-line";
  line.textContent = step.summary || "";

  content.append(head, role, line);

  const details = step.details || {};
  if (step.agent === "Query Agent") {
    const chips = document.createElement("div");
    chips.className = "trace-details";
    for (const keyword of (details.keywords || []).slice(0, 8)) {
      const chip = document.createElement("span");
      chip.className = "keyword-chip";
      chip.textContent = keyword;
      chips.appendChild(chip);
    }
    if (chips.childElementCount) content.appendChild(chips);
  }

  if (step.agent === "Policy Agent" && Array.isArray(details.retrieved)) {
    const chips = document.createElement("div");
    chips.className = "trace-details";
    const mode = document.createElement("span");
    mode.className = "keyword-chip";
    mode.textContent = details.generation === "llm" ? "LLM drafting" : "extractive drafting";
    const count = document.createElement("span");
    count.className = "keyword-chip";
    count.textContent = `${details.retrieved.length} passages retrieved`;
    chips.append(mode, count);
    content.appendChild(chips);

    const sources = document.createElement("div");
    sources.className = "trace-sources";
    for (const source of details.retrieved.slice(0, 3)) {
      const row = document.createElement("div");
      row.className = "trace-source";
      const title = document.createElement("span");
      title.textContent = `${source.doc_name} · p. ${source.page}`;
      const score = document.createElement("span");
      score.className = "score";
      score.textContent = `score ${Number(source.score || 0).toFixed(2)}`;
      row.append(title, score);
      sources.appendChild(row);
    }
    content.appendChild(sources);
  }

  if (step.agent === "Review Agent") {
    const checks = details.checks || [];
    if (checks.length) {
      const list = document.createElement("ul");
      list.className = "check-list";
      for (const check of checks) {
        const item = document.createElement("li");
        item.className = `check-item check-${check.status || "warning"}`;
        const icon = document.createElement("span");
        icon.className = "check-icon";
        icon.textContent = check.status === "pass" ? "✓" : check.status === "fail" ? "✕" : "!";
        const text = document.createElement("span");
        const checkName = document.createElement("span");
        checkName.className = "check-name";
        checkName.textContent = `${check.name}: `;
        text.append(checkName, document.createTextNode(check.detail || ""));
        item.append(icon, text);
        list.appendChild(item);
      }
      content.appendChild(list);
    }
  }

  wrapper.append(marker, content);
  return wrapper;
}

/* ------------------------------------------------------------------ documents */
async function uploadFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => /\.pdf$/i.test(file.name));
  if (!files.length) {
    toast("Please choose one or more PDF files.", "error");
    return;
  }

  const form = new FormData();
  for (const file of files) form.append("files", file);

  showUploadStatus(`Uploading and indexing ${files.length} file(s)…`);
  try {
    const response = await fetch("/api/upload", { method: "POST", body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok && !(data.uploaded || []).length) {
      const reason = data.detail || data.errors?.[0]?.error || `Upload failed (${response.status}).`;
      throw new Error(reason);
    }

    const uploaded = data.uploaded || [];
    const errors = data.errors || [];
    if (uploaded.length) {
      showUploadStatus(
        `Indexed ${uploaded.length} file(s) · ${uploaded.reduce((sum, item) => sum + item.chunks, 0)} chunks.`
      );
      toast(`Indexed ${uploaded.map((item) => item.doc_name).join(", ")}`, "success");
    }
    if (errors.length) {
      showUploadStatus(
        errors.map((error) => `${error.file}: ${error.error}`).join("\n"),
        true
      );
      toast(errors[0].error || "Some files could not be indexed.", "error");
    }
    await refreshDocuments();
  } catch (error) {
    showUploadStatus(error.message || "Upload failed.", true);
    toast(error.message || "Upload failed.", "error");
  }
}

function showUploadStatus(message, isError = false) {
  els.uploadStatus.hidden = false;
  els.uploadStatus.textContent = message;
  els.uploadStatus.classList.toggle("is-error", Boolean(isError));
}

async function deleteDocument(docName) {
  if (!window.confirm(`Remove "${docName}" from the index?`)) return;
  try {
    const data = await api("/api/documents/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_name: docName }),
    });
    applyDocuments(data.documents || [], data.total_chunks || 0);
    toast(`Removed ${docName}.`, "success");
  } catch (error) {
    toast(error.message || "Could not delete the document.", "error");
  }
}

async function loadSamples({ quiet = false } = {}) {
  if (state.loadingSamples) return;
  state.loadingSamples = true;
  els.loadSamples.disabled = true;
  if (!quiet) showUploadStatus("Indexing the bundled sample corpus…");
  try {
    const data = await api("/api/load-samples", { method: "POST" });
    applyDocuments(data.documents || [], data.total_chunks || 0);
    const loaded = data.loaded?.length || 0;
    const skipped = data.skipped?.length || 0;
    const failed = data.failed?.length || 0;
    const message = `Sample corpus: ${loaded} loaded, ${skipped} already present${
      failed ? `, ${failed} failed` : ""
    }.`;
    if (!quiet) showUploadStatus(message, failed > 0);
    if (loaded) toast(message, "success");
    if (failed && !quiet) toast(data.failed[0]?.error || "A sample failed to index.", "error");
  } catch (error) {
    if (!quiet) {
      showUploadStatus(error.message || "Could not load sample documents.", true);
      toast(error.message || "Could not load sample documents.", "error");
    }
  } finally {
    state.loadingSamples = false;
    els.loadSamples.disabled = false;
  }
}

async function resetIndex() {
  if (!window.confirm("Remove every indexed document? This cannot be undone.")) return;
  try {
    const data = await api("/api/reset", { method: "POST" });
    applyDocuments(data.documents || [], data.total_chunks || 0);
    toast("Document index cleared.", "success");
  } catch (error) {
    toast(error.message || "Could not clear the index.", "error");
  }
}

/* --------------------------------------------------------------------- helpers */
async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    const message =
      data.detail ||
      data.errors?.[0]?.error ||
      `Request failed with status ${response.status}.`;
    const error = new Error(message);
    error.payload = data;
    throw error;
  }
  return data;
}

function setComposerBusy(busy) {
  els.send.disabled = busy;
  els.send.classList.toggle("is-busy", busy);
  els.input.disabled = busy;
}

function resizeInput() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 150)}px`;
}

function scrollToLatest(element) {
  const isNarrow = window.matchMedia("(max-width: 880px)").matches;
  if (isNarrow) {
    element.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {
    els.chat.scrollTop = els.chat.scrollHeight;
  }
}

let toastTimer = null;
function toast(message, type = "") {
  if (!els.toast) return;
  els.toast.textContent = message;
  els.toast.className = `toast${type ? ` is-${type}` : ""}`;
  els.toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    els.toast.hidden = true;
  }, 4200);
}
