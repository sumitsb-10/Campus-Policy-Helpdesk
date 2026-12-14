"""Policy Agent: retrieves rules and drafts a citation-grounded answer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agents.base import overlap_ratio, sentence_split
from agents.query_agent import QueryAnalysis
from llm.client import LLMClient
from models import Citation
from rag.document_processor import DOMAIN_KEYWORDS
from rag.embeddings import keywords
from rag.retriever import RagRetriever, RetrievedChunk

_CITATION_MARKER_RE = re.compile(r"\[S(\d+)\]")
_PERCENT_RE = re.compile(r"\b\d{1,3}\s*%")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([%.,;:!?])")
_DIGIT_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CURRENCY_RE = re.compile(r"\b(?:rs\.?|inr|\u20b9)\s*\d", re.IGNORECASE)
_FEE_TERMS = {"fee", "fees", "fine", "penalty", "charge", "charges", "cost", "amount"}

# Headings and titles rarely contain a verb; policy statements do.
_VERB_CUES = (
    " is ", " are ", " was ", " were ", " must ", " shall ", " may ", " will ",
    " can ", " permitted ", " required ", " available ", " allowed ", " charged ",
    " applies ", " remains ", " submit ", " borrow ", " renew ", " apply ",
    " considered ", " notified ", " open ", " closed ", " due ", " contains ",
    " includes ", " provides ", " offers ", " collects ", " follows ",
)


def _is_substantive(sentence: str) -> bool:
    """Reject headings/labels that contain query words but no actual rule."""
    lowered = f" {sentence.lower()} "
    if any(cue in lowered for cue in _VERB_CUES):
        return True
    # Amount/date-only lines can be policy content, but only when they are
    # punctuated as a sentence; unpunctuated titles are not answers.
    return bool(_DIGIT_RE.search(sentence)) and sentence.rstrip().endswith(
        (".", "!", "?")
    )


def tidy(text: str) -> str:
    """Normalise spacing artefacts from PDF extraction."""
    text = text.replace(" %", "%")
    text = re.sub(r"\s+", " ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return text.strip()


def tidy_multiline(text: str) -> str:
    """Normalise each line while preserving paragraph/claim boundaries.

    LLM output often puts one factual sentence per line. Collapsing those
    newlines would turn the whole answer into a single review claim and let an
    unsupported sentence ride along with supported text.
    """
    lines = [tidy(line) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _sentence_relevance(sentence: str, analysis: QueryAnalysis) -> float:
    query_terms = set(analysis.keywords)
    if not query_terms:
        return 0.0
    sentence_terms = set(keywords(sentence))
    coverage = overlap_ratio(query_terms, sentence_terms)

    domain_hits = sum(
        1
        for needle in DOMAIN_KEYWORDS.get(analysis.domain, ())
        if needle in sentence.lower()
    )
    domain_bonus = min(0.2, 0.06 * domain_hits)

    numeric_bonus = 0.0
    query_numbers = {term for term in query_terms if any(ch.isdigit() for ch in term)}
    sentence_numbers = {term for term in sentence_terms if any(ch.isdigit() for ch in term)}
    if query_numbers and query_numbers & sentence_numbers:
        numeric_bonus = 0.15
    if _PERCENT_RE.search(analysis.original_query) and _PERCENT_RE.search(sentence):
        numeric_bonus += 0.1
    if query_terms & _FEE_TERMS and _CURRENCY_RE.search(sentence):
        numeric_bonus += 0.12

    return min(1.0, 0.8 * coverage + domain_bonus + numeric_bonus)


@dataclass
class PolicyDraft:
    """Draft answer produced by the Policy Agent, before review."""

    query: str
    domain: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    citation_source_ids: list[str] = field(default_factory=list)
    evidence: list[RetrievedChunk] = field(default_factory=list)
    used_evidence_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    generation: str = "extractive"

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "domain": self.domain,
            "answer": self.answer,
            "citations": [
                {"doc_name": c.doc_name, "page": c.page, "text": c.text}
                for c in self.citations
            ],
            "confidence": self.confidence,
            "generation": self.generation,
        }


SYSTEM_PROMPT = (
    "You are the Policy Agent in a campus policy helpdesk. Answer ONLY from the "
    "numbered evidence passages supplied by the user. Cite the passage behind "
    "every factual sentence using the marker [S1], [S2], etc. Never invent "
    "policies, percentages, dates, or fees. If the evidence does not answer the "
    "question, or passages contradict each other, say so explicitly. Keep the "
    "answer under 120 words."
)


class PolicyAgent:
    """Interprets retrieved policy passages into a grounded draft answer."""

    name = "Policy Agent"
    role = "Retrieves and interprets the governing rules from the documents"

    def __init__(self, retriever: RagRetriever, llm: LLMClient | None = None) -> None:
        self.retriever = retriever
        self.llm = llm

    # -------------------------------------------------------------- public API
    def draft(self, analysis: QueryAnalysis, hits: list[RetrievedChunk]) -> PolicyDraft:
        """Create a draft answer from retrieved evidence."""
        if not hits:
            return PolicyDraft(
                query=analysis.original_query,
                domain=analysis.domain,
                answer=(
                    "I could not find any indexed document that covers this "
                    "question. Human review is required."
                ),
                confidence=0.0,
            )

        if self.llm and self.llm.available:
            llm_draft = self._llm_draft(analysis, hits)
            if llm_draft is not None:
                return llm_draft

        return self._extractive_draft(analysis, hits)

    # -------------------------------------------------------------- extractive
    def _extractive_draft(
        self, analysis: QueryAnalysis, hits: list[RetrievedChunk]
    ) -> PolicyDraft:
        scored_sentences: list[tuple[float, str, RetrievedChunk]] = []
        for hit in hits:
            for sentence in sentence_split(hit.chunk.content):
                cleaned = tidy(sentence)
                if not 30 <= len(cleaned) <= 500:
                    continue
                if not _is_substantive(cleaned):
                    continue
                score = _sentence_relevance(cleaned, analysis)
                if score >= 0.12:
                    scored_sentences.append((score, cleaned, hit))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[float, str, RetrievedChunk]] = []
        seen: set[str] = set()
        per_document: dict[str, int] = {}
        for score, sentence, hit in scored_sentences:
            fingerprint = sentence.lower()[:80]
            if fingerprint in seen:
                continue
            if per_document.get(hit.chunk.doc_name, 0) >= 4:
                continue
            seen.add(fingerprint)
            per_document[hit.chunk.doc_name] = per_document.get(hit.chunk.doc_name, 0) + 1
            selected.append((score, sentence, hit))
            if len(selected) >= 5:
                break

        if not selected:
            best = max((hit.score for hit in hits), default=0.0)
            return PolicyDraft(
                query=analysis.original_query,
                domain=analysis.domain,
                answer=(
                    "The retrieved passages do not contain a passage that clearly "
                    "answers this question. Human review is required rather than "
                    "guessing."
                ),
                evidence=hits,
                confidence=round(min(0.1, best), 2),
            )

        citations: list[Citation] = []
        citation_source_ids: list[str] = []
        citation_index_by_chunk: dict[str, int] = {}
        bullet_lines: list[str] = []
        used_ids: list[str] = []

        for _, sentence, hit in selected:
            chunk = hit.chunk
            if chunk.id not in citation_index_by_chunk:
                citations.append(
                    Citation(
                        doc_name=chunk.doc_name,
                        page=chunk.page,
                        text=tidy(chunk.content),
                    )
                )
                citation_source_ids.append(chunk.id)
                citation_index_by_chunk[chunk.id] = len(citations)
                used_ids.append(chunk.id)
            marker = citation_index_by_chunk[chunk.id]
            bullet_lines.append(f"• {sentence} [{marker}]")

        answer = "Based on the indexed documents:\n" + "\n".join(bullet_lines)

        top_scores = sorted((score for _, _, _ in selected), reverse=True)[:3]
        sentence_component = sum(top_scores) / len(top_scores)
        retrieval_component = sum(
            sorted((hit.score for hit in hits), reverse=True)[:3]
        ) / min(3, len(hits))
        diversity = min(1.0, len(citations) / 2)
        confidence = round(
            min(0.95, 0.45 * sentence_component + 0.4 * retrieval_component + 0.1 * diversity),
            2,
        )

        return PolicyDraft(
            query=analysis.original_query,
            domain=analysis.domain,
            answer=answer,
            citations=citations,
            citation_source_ids=citation_source_ids,
            evidence=hits,
            used_evidence_ids=used_ids,
            confidence=confidence,
            generation="extractive",
        )

    # -------------------------------------------------------------- LLM path
    def _llm_draft(
        self, analysis: QueryAnalysis, hits: list[RetrievedChunk]
    ) -> PolicyDraft | None:
        if self.llm is None or not self.llm.available:
            return None
        context = self.retriever.context_block(hits[:6])
        prompt = (
            f"Question: {analysis.original_query}\n"
            f"Detected policy domain: {analysis.domain}\n\n"
            f"Evidence passages:\n{context}\n\n"
            "Write the answer now, with [S#] citation markers after each factual "
            "sentence. If evidence is insufficient or contradictory, state that."
        )
        raw = self.llm.complete(SYSTEM_PROMPT, prompt)
        if not raw or len(raw) < 20:
            return None

        citations: list[Citation] = []
        citation_source_ids: list[str] = []
        index_by_evidence: dict[int, int] = {}
        for match in _CITATION_MARKER_RE.finditer(raw):
            evidence_number = int(match.group(1))
            if not 1 <= evidence_number <= len(hits):
                continue
            if evidence_number in index_by_evidence:
                continue
            hit = hits[evidence_number - 1]
            citations.append(
                Citation(
                    doc_name=hit.chunk.doc_name,
                    page=hit.chunk.page,
                    text=tidy(hit.chunk.content),
                )
            )
            citation_source_ids.append(hit.chunk.id)
            index_by_evidence[evidence_number] = len(citations)

        if not citations:
            # No usable citations means the reviewer cannot ground the answer.
            return None

        answer = tidy_multiline(raw)
        confidence = round(min(0.9, 0.55 + 0.1 * min(3, len(citations))), 2)
        return PolicyDraft(
            query=analysis.original_query,
            domain=analysis.domain,
            answer=answer,
            citations=citations,
            citation_source_ids=citation_source_ids,
            evidence=hits,
            used_evidence_ids=[hit.chunk.id for hit in hits],
            confidence=confidence,
            generation="llm",
        )
