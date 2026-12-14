"""Review Agent: grounds answers in citations, corrects unsupported claims,
and escalates contradictions or missing evidence to a human."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agents.base import overlap_ratio, sentence_split, split_sentences, token_match
from agents.policy_agent import PolicyDraft
from agents.query_agent import QueryAnalysis
from models import Citation, DocumentChunk
from rag.embeddings import keywords, tokenize
from rag.store_base import BaseChunkStore

VERDICT_VERIFIED = "verified"
VERDICT_CORRECTED = "corrected"
VERDICT_CONFLICT = "conflict"
VERDICT_INSUFFICIENT = "insufficient_evidence"

MARKER_RE = re.compile(r"\[S?(\d+)\]")
PERCENT_RE = re.compile(r"\b\d{1,3}\s*%")
DATE_RE = re.compile(
    r"\b\d{1,2}\s+(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+\d{4}\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    re.IGNORECASE,
)
TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.IGNORECASE)
TIME_WINDOW_RE = re.compile(
    r"(\d{1,2}(?::\d{2})?\s*(?:am|pm))\s*"
    r"(?:to|until|-|\u2013)\s*"
    r"(\d{1,2}(?::\d{2})?\s*(?:am|pm))",
    re.IGNORECASE,
)
DAY_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b",
    re.IGNORECASE,
)

REQUIREMENT_CUES = (
    "minimum", "mandatory", "required", "requirement", "relax", "condon",
    "at least", "below", "remain", "shortage", "detained", "closed", "open",
    "deadline", "due", "within", "fee", "curfew", "shall not", "permitted",
)

META_PREFIXES = (
    "based on the indexed documents",
    "sources:",
    "source:",
    "i could not find",
    "the retrieved passages",
    "human review",
    "reviewer note",
    "note:",
    "important:",
    "conflicting evidence",
)

# Subject nouns used to check that an answer is about the requested topic.
# A question such as "hostel fees" must be supported by a passage that links
# hostels to fees, not by an unrelated late-fee sentence plus a curfew sentence.
SUBJECT_ANCHORS: dict[str, tuple[str, ...]] = {
    "attendance": (
        "attendance", "absent", "absence", "condonation", "detained",
        "detention", "shortage",
    ),
    "scholarship": ("scholarship", "scholarships", "nsp", "merit"),
    "library": (
        "library", "librarian", "book", "books", "borrow", "borrowing",
        "renewal", "journal", "journals",
    ),
    "exams": (
        "exam", "exams", "examination", "examinations", "revaluation",
        "retotalling", "re-totalling", "result", "results", "marks", "cgpa",
    ),
    "hostel": ("hostel", "hostels", "mess", "warden", "curfew", "accommodation"),
    "fees": (
        "fee", "fees", "fine", "fines", "penalty", "penalties", "tuition",
        "refund", "charge", "charges",
    ),
    "discipline": ("ragging", "discipline", "dress", "identity"),
}

# Generic words that sit next to a number without identifying what the number
# applies to. The numeric binding check ignores these when it looks for the
# nearest rule term (e.g. "revaluation" in "revaluation fee Rs. 500").
_NUMERIC_NEIGHBOR_SKIP = {
    "rs", "inr", "rupee", "rupees", "fee", "fees", "fine", "fines",
    "penalty", "penalties", "charge", "charges", "amount", "maximum",
    "minimum", "per", "day", "days", "month", "months", "year", "years",
    "subject", "subjects", "paper", "papers", "student", "students",
    "semester", "semesters", "course", "courses", "late", "due", "overdue",
    "am", "pm", "up", "to", "of", "at", "from", "after", "before",
    "within", "under", "both", "and", "or", "the", "is", "are", "will",
    "be", "a", "an", "for", "on", "in", "by", "as", "if", "it", "its",
}

# Fee-like rules are compared by the subject they attach to, so a library late
# fee is not treated as a contradiction with a hostel late fee.
FEE_SUBJECTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("revaluation", ("revaluation",)),
    ("re-totalling", ("re-totalling", "retotalling", "re totalling", "totalling")),
    ("ragging", ("ragging",)),
    ("hostel", ("hostel", "hostels", "mess")),
    ("library", ("library", "book", "books", "borrow", "borrowing", "overdue")),
    ("tuition", ("tuition",)),
    ("transport", ("bus pass", "bus fee", "transport fee")),
    ("scholarship", ("scholarship",)),
    ("exam", ("exam", "exams", "examination")),
    ("refund", ("refund",)),
)
_FEE_TERM_RE = re.compile(
    r"\b(?:fee|fees|fine|fines|penalty|penalties|charge|charges)\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"\b(?:rs\.?|inr|\u20b9)\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE
)


@dataclass
class Conflict:
    """A contradiction detected between two or more documents."""

    topic: str
    summary: str
    values: list[dict] = field(default_factory=list)
    severity: str = "high"

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "summary": self.summary,
            "values": self.values,
            "severity": self.severity,
        }


@dataclass
class ReviewResult:
    """Output of the Review Agent, ready for the API/UI."""

    verdict: str
    needs_human_review: bool
    final_answer: str
    citations: list[Citation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    coverage: float = 0.0
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "needs_human_review": self.needs_human_review,
            "final_answer": self.final_answer,
            "citations": [
                {"doc_name": c.doc_name, "page": c.page, "text": c.text}
                for c in self.citations
            ],
            "notes": self.notes,
            "corrections": self.corrections,
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "checks": self.checks,
            "coverage": round(self.coverage, 2),
            "confidence": self.confidence,
        }


@dataclass
class _Claim:
    text: str
    citation_indexes: list[int] = field(default_factory=list)
    coverage: float = 0.0


def _clean_claim(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^[•\-*\u2022]\s*", "", line)
    line = re.sub(r"^\d+[.)]\s+", "", line)
    line = MARKER_RE.sub("", line)
    line = re.sub(r"\s+([%.,;:!?])", r"\1", line)
    return line.strip()


def _term_set(text: str) -> set[str]:
    return set(keywords(text))


def _numbers(text: str) -> set[str]:
    return {term for term in _term_set(text) if any(ch.isdigit() for ch in term)}


def _split_claim_sentences(text: str) -> list[str]:
    """Split a block into sentences while keeping trailing citation markers.

    "Sentence one. [1] Sentence two. [2]" splits with the marker at the start
    of the next piece; reattach it to the sentence it actually supports.
    """
    merged: list[str] = []
    for sentence in split_sentences(text, min_length=1):
        marker_prefix = re.match(r"^(?:\s*\[S?\d+\])+\s*", sentence)
        if marker_prefix and merged:
            merged[-1] = f"{merged[-1]} {marker_prefix.group(0).strip()}"
            remainder = sentence[marker_prefix.end() :].strip()
            if remainder:
                merged.append(remainder)
        else:
            merged.append(sentence)
    return merged


def _nearest_rule_term(tokens: list[str], position: int) -> str | None:
    """Find the closest meaningful term around a number in a claim."""
    for distance in range(1, 9):
        for candidate_position in (position - distance, position + distance):
            if not 0 <= candidate_position < len(tokens):
                continue
            candidate = tokens[candidate_position]
            if any(ch.isdigit() for ch in candidate):
                continue
            if len(candidate) < 3 or candidate in _NUMERIC_NEIGHBOR_SKIP:
                continue
            return candidate
    return None


def _number_bound_to_term(
    chunk_tokens: list[str], number: str, neighbor: str
) -> bool:
    """Check that a number occurs near the same rule term in the source chunk."""
    positions = [index for index, token in enumerate(chunk_tokens) if token == number]
    if not positions:
        return False
    for position in positions:
        for distance in range(1, 9):
            for candidate_position in (position - distance, position + distance):
                if not 0 <= candidate_position < len(chunk_tokens):
                    continue
                candidate = chunk_tokens[candidate_position]
                if token_match(neighbor, candidate):
                    return True
    return False


def _numeric_binding_ok(claim_text: str, chunk_text: str) -> bool:
    """Require amounts/percentages/dates to stay attached to their rule term.

    Existence alone is not enough: if a draft swaps "revaluation Rs. 200" and
    "re-totalling Rs. 500" while both numbers appear in the passage, the claim
    must still fail because each number is no longer near its own subject.
    """
    chunk_tokens = tokenize(chunk_text)
    clauses = re.split(
        r"\s+(?:and|while|whereas)\s+|;", claim_text, flags=re.IGNORECASE
    )
    for clause in clauses:
        claim_tokens = tokenize(clause)
        numbers = {
            token for token in claim_tokens if any(ch.isdigit() for ch in token)
        }
        for index, token in enumerate(claim_tokens):
            if token not in numbers:
                continue
            neighbor = _nearest_rule_term(claim_tokens, index)
            if neighbor is None:
                continue
            if not _number_bound_to_term(chunk_tokens, token, neighbor):
                return False
    return True


class ReviewAgent:
    """Validates the draft against evidence, correcting or escalating it."""

    name = "Review Agent"
    role = "Audits citations, detects conflicts, and protects against unsupported answers"

    COVERAGE_THRESHOLD = 0.5
    GENERAL_COVERAGE_THRESHOLD = 0.65
    GROUNDING_THRESHOLD = 0.5

    # ------------------------------------------------------------------ public
    def review(
        self,
        analysis: QueryAnalysis,
        draft: PolicyDraft,
        store: BaseChunkStore | None = None,
        candidate_chunks: list[DocumentChunk] | None = None,
    ) -> ReviewResult:
        checks: list[dict] = []
        notes: list[str] = []
        corrections: list[str] = []

        # 1. Map draft evidence by chunk id for verification.
        evidence_by_id = {hit.chunk.id: hit.chunk for hit in draft.evidence}
        citations = list(draft.citations)
        source_ids = list(draft.citation_source_ids)
        if len(source_ids) < len(citations):
            source_ids.extend([""] * (len(citations) - len(source_ids)))

        # 2. Validate citation sources against retrieved evidence.
        invalid_indexes: set[int] = set()
        for index, citation in enumerate(citations):
            source_id = source_ids[index] if index < len(source_ids) else ""
            chunk = evidence_by_id.get(source_id)
            if chunk is None:
                chunk = next(
                    (
                        candidate
                        for candidate in evidence_by_id.values()
                        if candidate.doc_name == citation.doc_name
                        and candidate.page == citation.page
                    ),
                    None,
                )
                if chunk is not None:
                    source_ids[index] = chunk.id
            if chunk is None:
                invalid_indexes.add(index)
                corrections.append(
                    f"Removed citation {index + 1} ({citation.doc_name}, p.{citation.page}): "
                    "the passage was not part of the retrieved evidence."
                )
        if invalid_indexes:
            checks.append(
                {
                    "name": "Citation validation",
                    "status": "warning",
                    "detail": f"Removed {len(invalid_indexes)} unverifiable citation(s).",
                }
            )
        else:
            checks.append(
                {
                    "name": "Citation validation",
                    "status": "pass" if citations else "fail",
                    "detail": (
                        f"{len(citations)} citation(s) map to retrieved passages."
                        if citations
                        else "The draft contains no citations."
                    ),
                }
            )

        # 3. Verify each claim sentence against its cited passage. LLM drafts
        # can put several sentences on one line, so split blocks into sentences
        # before checking rather than trusting line breaks alone.
        claims: list[_Claim] = []
        stripped_claims = 0
        query_terms = set(analysis.keywords) or set(
            keywords(analysis.original_query)
        )
        for block in draft.answer.splitlines():
            stripped = block.strip()
            if not stripped or stripped.lower().startswith(META_PREFIXES):
                continue
            for sentence in _split_claim_sentences(stripped):
                marker_indexes = [
                    int(value) - 1 for value in MARKER_RE.findall(sentence)
                ]
                claim_text = _clean_claim(sentence)
                if len(claim_text.split()) < 4:
                    continue

                valid_indexes = [
                    index
                    for index in marker_indexes
                    if 0 <= index < len(citations) and index not in invalid_indexes
                ]

                supported_by: list[int] = []
                claim_terms = _term_set(claim_text)
                claim_numbers = _numbers(claim_text)

                for index in valid_indexes:
                    chunk = evidence_by_id.get(source_ids[index])
                    if chunk is None:
                        continue
                    similarity = overlap_ratio(claim_terms, _term_set(chunk.content))
                    chunk_numbers = _numbers(chunk.content)
                    numbers_ok = claim_numbers.issubset(
                        chunk_numbers
                    ) and _numeric_binding_ok(claim_text, chunk.content)
                    if similarity >= self.GROUNDING_THRESHOLD and numbers_ok:
                        supported_by.append(index)

                if not supported_by:
                    # Try to reassign to the best matching retrieved passage.
                    best_index = -1
                    best_similarity = 0.0
                    for index in range(len(citations)):
                        chunk = evidence_by_id.get(source_ids[index])
                        if chunk is None:
                            continue
                        similarity = overlap_ratio(
                            claim_terms, _term_set(chunk.content)
                        )
                        numbers_ok = claim_numbers.issubset(
                            _numbers(chunk.content)
                        ) and _numeric_binding_ok(claim_text, chunk.content)
                        if numbers_ok and similarity > best_similarity:
                            best_similarity = similarity
                            best_index = index
                    if (
                        best_index >= 0
                        and best_similarity >= self.GROUNDING_THRESHOLD
                    ):
                        supported_by = [best_index]
                        corrections.append(
                            f'Re-cited claim "…{claim_text[-60:]}" to '
                            f"{citations[best_index].doc_name} "
                            f"p.{citations[best_index].page}."
                        )
                    else:
                        stripped_claims += 1
                        corrections.append(
                            f'Removed unsupported statement: "{claim_text[:120]}".'
                        )
                        continue
                elif valid_indexes and set(supported_by) != set(valid_indexes):
                    dropped = set(valid_indexes) - set(supported_by)
                    for index in dropped:
                        corrections.append(
                            f"Pruned citation {index + 1}: it does not support "
                            "the statement."
                        )

                claim_coverage = self._claim_coverage(query_terms, claim_text)
                claims.append(
                    _Claim(
                        text=claim_text,
                        citation_indexes=sorted(set(supported_by)),
                        coverage=claim_coverage,
                    )
                )

        if stripped_claims:
            checks.append(
                {
                    "name": "Claim grounding",
                    "status": "warning",
                    "detail": (
                        f"{len(claims)} claim(s) verified; {stripped_claims} "
                        "unsupported claim(s) removed."
                    ),
                }
            )
        else:
            checks.append(
                {
                    "name": "Claim grounding",
                    "status": "pass" if claims else "fail",
                    "detail": (
                        f"Every answer sentence is supported by a cited passage "
                        f"({len(claims)} claim(s))."
                        if claims
                        else "No claim could be grounded in the retrieved evidence."
                    ),
                }
            )

        # 4. Numeric consistency is enforced inside claim grounding; report it.
        checks.append(
            {
                "name": "Numeric consistency",
                "status": "pass" if claims else "warning",
                "detail": (
                    "Percentages, dates, and amounts in the answer appear in the "
                    "cited passages near the same rule terms."
                    if claims
                    else "No grounded numeric claims to verify."
                ),
            }
        )

        # 5. Coverage of the original question by the grounded claims as a whole.
        matched_terms: set[str] = set()
        for claim in claims:
            matched_terms |= self._matched_terms(query_terms, claim.text)
        coverage = (
            len(matched_terms) / len(query_terms) if query_terms else 0.0
        )
        # A question that combines subjects (e.g. "hostel fine") needs a single
        # grounded statement that connects them or the answer may be about a
        # different policy that happens to share a keyword.
        missing_subject_links = self._missing_subject_links(query_terms, claims)
        threshold = (
            self.GENERAL_COVERAGE_THRESHOLD
            if analysis.domain == "general"
            else self.COVERAGE_THRESHOLD
        )
        coverage_pass = (
            bool(claims)
            and coverage >= threshold
            and not missing_subject_links
        )
        detail = (
            f"The grounded answer covers {round(coverage * 100)}% of the "
            f"question's key terms (threshold {round(threshold * 100)}%)."
        )
        if missing_subject_links:
            detail += (
                " No single grounded statement connects the requested subjects: "
                + ", ".join(sorted(missing_subject_links))
                + "."
            )
        checks.append(
            {
                "name": "Evidence coverage",
                "status": "pass" if coverage_pass else "fail",
                "detail": detail,
            }
        )

        # 6. Conflict sweep across all indexed passages in this domain.
        conflicts: list[Conflict] = []
        if analysis.domain != "general":
            domain_chunks = (
                candidate_chunks
                if candidate_chunks is not None
                else (store.domain_chunks(analysis.domain) if store else [])
            )
            conflicts = self._detect_conflicts(analysis.domain, domain_chunks)
        if conflicts:
            checks.append(
                {
                    "name": "Conflict scan",
                    "status": "warning",
                    "detail": (
                        f"{len(conflicts)} conflicting rule set(s) found across documents."
                    ),
                }
            )
        else:
            checks.append(
                {
                    "name": "Conflict scan",
                    "status": "pass",
                    "detail": "No contradiction found among matching passages.",
                }
            )

        # 7. Decide the verdict and construct the final response.
        # The composed answer and citation list are produced together so that
        # citation markers are renumbered if unsupported sources were pruned.
        needs_human_review = False
        verdict = VERDICT_VERIFIED

        if not coverage_pass:
            verdict = VERDICT_INSUFFICIENT
            needs_human_review = True
            missing = self._missing_terms(analysis, claims)
            notes.append(
                "The indexed documents do not contain enough evidence to answer this "
                "question reliably."
            )
            if missing:
                notes.append("Question terms not covered by evidence: " + ", ".join(missing) + ".")
            notes.append("Escalated for human review; no policy was invented.")
            final_answer = (
                "I don't have enough evidence in the uploaded documents to answer "
                "this reliably. The closest passages do not address the question "
                "directly, so this enquiry has been escalated for human review "
                "rather than answered with a guess."
            )
            final_citations: list[Citation] = []
        elif conflicts:
            verdict = VERDICT_CONFLICT
            needs_human_review = True
            notes.append(
                "Conflicting policies were found in the uploaded documents. The "
                "answer shows both sides, but a human must decide which rule applies."
            )
            final_answer, final_citations = self._compose_grounded_answer(
                claims, citations, source_ids
            )
            final_answer += (
                "\n\n⚠ Conflicting evidence: the documents state different rules on "
                "this topic. Please treat this answer as provisional and obtain "
                "human confirmation."
            )
        elif corrections:
            verdict = VERDICT_CORRECTED
            notes.append(
                "The reviewer corrected the draft by removing or re-citing "
                "statements that the retrieved evidence did not support."
            )
            final_answer, final_citations = self._compose_grounded_answer(
                claims, citations, source_ids
            )
        else:
            final_answer, final_citations = self._compose_grounded_answer(
                claims, citations, source_ids
            )
            notes.append("All answer statements are supported by the cited evidence.")

        if not claims and verdict != VERDICT_INSUFFICIENT:
            verdict = VERDICT_INSUFFICIENT
            needs_human_review = True
            final_answer = (
                "The reviewer could not verify any part of the drafted answer "
                "against the uploaded documents, so the enquiry has been escalated "
                "for human review."
            )
            final_citations = []
            notes.append("No grounded answer survived review.")

        confidence = round(
            min(0.95, draft.confidence * (0.6 + 0.4 * coverage)), 2
        )
        if needs_human_review:
            confidence = min(confidence, 0.35 if verdict == VERDICT_CONFLICT else 0.2)

        return ReviewResult(
            verdict=verdict,
            needs_human_review=needs_human_review,
            final_answer=final_answer,
            citations=final_citations,
            notes=notes,
            corrections=corrections,
            conflicts=conflicts,
            checks=checks,
            coverage=coverage,
            confidence=confidence,
        )

    # -------------------------------------------------------------- composition
    @staticmethod
    def _compose_grounded_answer(
        claims: list[_Claim],
        citations: list[Citation],
        source_ids: list[str],
    ) -> tuple[str, list[Citation]]:
        """Compose the final answer and renumber markers to the pruned citations."""
        used = sorted(
            {index for claim in claims for index in claim.citation_indexes}
        )
        key_to_new: dict[str, int] = {}
        old_to_new: dict[int, int] = {}
        unique: list[Citation] = []
        for index in used:
            if not 0 <= index < len(citations):
                continue
            source_id = source_ids[index] if index < len(source_ids) else ""
            key = source_id or f"{citations[index].doc_name}|{citations[index].page}"
            if key not in key_to_new:
                key_to_new[key] = len(unique)
                unique.append(citations[index])
            old_to_new[index] = key_to_new[key]

        lines: list[str] = []
        for claim in claims:
            markers = "".join(
                f" [{old_to_new[index] + 1}]"
                for index in sorted(set(claim.citation_indexes))
                if index in old_to_new
            )
            lines.append(f"• {claim.text}{markers}")
        return "\n".join(lines), unique

    @staticmethod
    def _matched_terms(query_terms: set[str], claim_text: str) -> set[str]:
        """Semantic term matching: hours ~ 9 PM, fee ~ Rs. 200, deadline ~ 15 Nov."""
        claim_terms = _term_set(claim_text)
        matched: set[str] = set()
        for term in query_terms:
            if any(token_match(term, candidate) for candidate in claim_terms):
                matched.add(term)
                continue
            if term in ("timing", "timings", "hours", "open", "opening", "close", "closing"):
                if TIME_RE.search(claim_text):
                    matched.add(term)
                continue
            if term in ("fee", "fees", "fine", "penalty", "charge", "charges", "cost"):
                if (
                    re.search(r"\b(?:rs\.?|inr|₹)\s*\d", claim_text, re.IGNORECASE)
                    or any(
                        candidate in {"fee", "fees", "fine", "penalty", "charged"}
                        for candidate in claim_terms
                    )
                ):
                    matched.add(term)
                continue
            if term in ("deadline", "date", "due", "last", "apply"):
                if DATE_RE.search(claim_text):
                    matched.add(term)
        return matched

    @classmethod
    def _claim_coverage(cls, query_terms: set[str], claim_text: str) -> float:
        if not query_terms:
            return 0.0
        return len(cls._matched_terms(query_terms, claim_text)) / len(query_terms)

    @staticmethod
    def _anchor_domain(term: str) -> str | None:
        """Return the policy domain a subject noun belongs to, if any."""
        for domain, anchors in SUBJECT_ANCHORS.items():
            for anchor in anchors:
                if (
                    term == anchor
                    or term.rstrip("s") == anchor.rstrip("s")
                    or token_match(term, anchor)
                ):
                    return domain
        return None

    @classmethod
    def _anchor_domains(cls, terms: set[str]) -> set[str]:
        """Return the subject domains represented by a set of query terms."""
        domains: set[str] = set()
        for term in terms:
            domain = cls._anchor_domain(term)
            if domain:
                domains.add(domain)
        return domains

    @classmethod
    def _missing_subject_links(
        cls, query_terms: set[str], claims: list[_Claim]
    ) -> set[str]:
        """Find multi-subject questions that no single grounded claim connects.

        "Hostel fine" combines a hostel subject with a fee rule. A hostel
        curfew sentence plus an unrelated generic late-fee sentence must not pass
        as an answer: one supported claim has to mention both subjects.
        """
        query_domains = cls._anchor_domains(query_terms)
        if len(query_domains) < 2:
            return set()
        claim_domains = [
            cls._anchor_domains(_term_set(claim.text)) for claim in claims
        ]
        if any(query_domains <= domains for domains in claim_domains):
            return set()
        return query_domains

    def _missing_terms(self, analysis: QueryAnalysis, claims: list[_Claim]) -> list[str]:
        query_terms = set(analysis.keywords) or set(keywords(analysis.original_query))
        covered: set[str] = set()
        for claim in claims:
            covered |= self._matched_terms(query_terms, claim.text)
        return sorted(query_terms - covered)[:6]

    # -------------------------------------------------------------- conflicts
    def _detect_conflicts(
        self, domain: str, chunks: list[DocumentChunk]
    ) -> list[Conflict]:
        if not chunks:
            return []
        conflicts: list[Conflict] = []
        if domain == "attendance":
            conflicts.extend(self._attendance_conflicts(chunks))
        elif domain == "library":
            conflicts.extend(self._library_conflicts(chunks))
        elif domain == "scholarship":
            conflicts.extend(
                self._deadline_conflicts(chunks, "scholarship", "Scholarship deadline")
            )
        elif domain == "exams":
            conflicts.extend(
                self._deadline_conflicts(
                    chunks, "revaluation", "Examination revaluation window"
                )
            )
        elif domain == "hostel":
            conflicts.extend(
                self._time_conflicts(chunks, ("hostel", "curfew"), "Hostel curfew time")
            )
        # Fee and fine contradictions are checked in every domain because the
        # same amount can be reached through a hostel, library, or exam query.
        conflicts.extend(self._fee_conflicts(domain, chunks))
        return conflicts

    @staticmethod
    def _requirement_sentences(
        chunks: list[DocumentChunk], domain_needles: tuple[str, ...]
    ) -> dict[str, dict]:
        rules: dict[str, dict] = {}
        for chunk in chunks:
            for sentence in sentence_split(chunk.content):
                lowered = sentence.lower()
                if not any(needle in lowered for needle in domain_needles):
                    continue
                if not any(cue in lowered for cue in REQUIREMENT_CUES):
                    continue
                entry = rules.setdefault(
                    chunk.doc_name,
                    {"values": set(), "page": chunk.page, "sentences": []},
                )
                if len(entry["sentences"]) < 3:
                    entry["sentences"].append((chunk.page, sentence))
        return rules

    def _attendance_conflicts(self, chunks: list[DocumentChunk]) -> list[Conflict]:
        rules = self._requirement_sentences(chunks, ("attendance", "absent"))
        doc_values: dict[str, dict] = {}
        for doc_name, entry in rules.items():
            values: set[str] = set()
            representative = ""
            for _page, sentence in entry["sentences"]:
                values.update(match.group(0).replace(" ", "") for match in PERCENT_RE.finditer(sentence))
                if not representative:
                    representative = sentence
            if not values:
                continue
            doc_values[doc_name] = {
                "values": sorted(values, key=lambda value: int(re.sub(r"\D", "", value) or 0)),
                "page": entry["page"],
                "excerpt": representative,
            }

        if len(doc_values) < 2:
            return []
        distinct = {tuple(entry["values"]) for entry in doc_values.values()}
        if len(distinct) < 2:
            return []
        return [self._conflict_from_rules("Minimum attendance requirement", doc_values)]

    @staticmethod
    def _day_contexts(text: str) -> set[str]:
        """Normalise the days a schedule applies to (weekday, Saturday, ...)."""
        lowered = text.lower()
        contexts: set[str] = set()
        if re.search(r"\bweekdays?\b", lowered) or re.search(
            r"monday\s*(?:to|through|until|-|\u2013)\s*friday", lowered
        ):
            contexts.add("weekday")
        if "saturday" in lowered:
            contexts.add("saturday")
        if "sunday" in lowered:
            contexts.add("sunday")
        if not contexts:
            for day in ("monday", "tuesday", "wednesday", "thursday", "friday"):
                if day in lowered:
                    contexts.add(day)
        return contexts or {"general"}

    def _library_conflicts(self, chunks: list[DocumentChunk]) -> list[Conflict]:
        """Compare library schedules only when they apply to the same days.

        A weekday 8:00 AM-9:00 PM schedule and a Saturday 9:00 AM-5:00 PM
        schedule are compatible, not contradictory.
        """
        rules: dict[str, dict[str, dict]] = {}
        for chunk in chunks:
            for sentence in sentence_split(chunk.content):
                lowered = sentence.lower()
                if "library" not in lowered:
                    continue
                windows = list(TIME_WINDOW_RE.finditer(sentence))
                if not windows:
                    if "closed" not in lowered:
                        continue
                    for context in self._day_contexts(sentence):
                        entry = rules.setdefault(chunk.doc_name, {}).setdefault(
                            context,
                            {
                                "values": set(),
                                "page": chunk.page,
                                "excerpt": sentence,
                            },
                        )
                        entry["values"].add("closed")
                    continue

                for index, window in enumerate(windows):
                    suffix_end = (
                        windows[index + 1].start()
                        if index + 1 < len(windows)
                        else len(sentence)
                    )
                    suffix = sentence[window.end() : suffix_end]
                    contexts = self._day_contexts(suffix)
                    if contexts == {"general"}:
                        prefix_start = (
                            windows[index - 1].end() if index else 0
                        )
                        contexts = self._day_contexts(
                            sentence[prefix_start : window.start()]
                        )
                    opening = window.group(1).lower().replace(" ", "")
                    closing = window.group(2).lower().replace(" ", "")
                    value = f"{opening}-{closing}"
                    for context in contexts:
                        entry = rules.setdefault(chunk.doc_name, {}).setdefault(
                            context,
                            {
                                "values": set(),
                                "page": chunk.page,
                                "excerpt": sentence,
                            },
                        )
                        entry["values"].add(value)

        conflicts: list[Conflict] = []
        all_contexts = {
            context
            for doc_rules in rules.values()
            for context in doc_rules
        }
        for context in sorted(all_contexts):
            doc_values = {
                doc_name: {
                    "values": sorted(doc_rules[context]["values"]),
                    "page": doc_rules[context]["page"],
                    "excerpt": doc_rules[context]["excerpt"],
                }
                for doc_name, doc_rules in rules.items()
                if context in doc_rules and doc_rules[context]["values"]
            }
            if len(doc_values) < 2:
                continue
            if len({tuple(entry["values"]) for entry in doc_values.values()}) < 2:
                continue
            topic = (
                "Library opening hours"
                if context == "general"
                else f"Library opening hours ({context})"
            )
            conflicts.append(self._conflict_from_rules(topic, doc_values))
        return conflicts

    @staticmethod
    def _fee_subject(lowered: str) -> str:
        for subject, needles in FEE_SUBJECTS:
            if any(needle in lowered for needle in needles):
                return subject
        return ""

    @staticmethod
    def _fee_kind(lowered: str) -> str:
        if "late fee" in lowered or "late fees" in lowered or "overdue" in lowered:
            return "late fee"
        if "penalty" in lowered or "penalties" in lowered:
            return "penalty"
        if "fine" in lowered or "fines" in lowered:
            return "fine"
        return "fee"

    @classmethod
    def _fee_key(cls, subject: str, kind: str) -> str:
        if subject in {"library", "hostel"} and kind in {
            "late fee",
            "fine",
            "penalty",
            "fee",
        }:
            return f"{subject} fee"
        if subject:
            return f"{subject} {kind}"
        return kind

    def _fee_conflicts(
        self, domain: str, chunks: list[DocumentChunk]
    ) -> list[Conflict]:
        """Detect contradictory amounts for the same fee subject.

        Clauses are compared separately so the revaluation fee and the
        re-totalling fee in one sentence are not treated as one rule.
        """
        fallback_subject = (
            domain if domain in {"library", "hostel", "exams", "discipline"} else ""
        )
        rules: dict[str, dict[str, dict]] = {}
        for chunk in chunks:
            for sentence in sentence_split(chunk.content):
                if not _FEE_TERM_RE.search(sentence):
                    continue
                sentence_lower = sentence.lower()
                sentence_kind = self._fee_kind(sentence_lower)
                clauses = re.split(
                    r"\s+(?:and|while|whereas)\s+|;", sentence, flags=re.IGNORECASE
                )
                for clause in clauses:
                    amounts = list(_CURRENCY_RE.finditer(clause))
                    if not amounts:
                        continue
                    clause_lower = clause.lower()
                    subject = self._fee_subject(clause_lower) or fallback_subject
                    kind = self._fee_kind(clause_lower) or sentence_kind
                    key = self._fee_key(subject, kind)
                    entry = rules.setdefault(key, {}).setdefault(
                        chunk.doc_name,
                        {
                            "values": set(),
                            "page": chunk.page,
                            "excerpt": sentence,
                        },
                    )
                    for amount in amounts:
                        entry["values"].add(
                            "rs." + amount.group(1).replace(",", "")
                        )

        conflicts: list[Conflict] = []
        for key, doc_entries in rules.items():
            if len(doc_entries) < 2:
                continue
            if len({tuple(sorted(entry["values"])) for entry in doc_entries.values()}) < 2:
                continue
            conflicts.append(
                self._conflict_from_rules(f"{key.title()} amount", doc_entries)
            )
        return conflicts

    def _deadline_conflicts(
        self,
        chunks: list[DocumentChunk],
        domain_needle: str,
        topic: str,
    ) -> list[Conflict]:
        rules: dict[str, dict] = {}
        for chunk in chunks:
            for sentence in sentence_split(chunk.content):
                lowered = sentence.lower()
                if domain_needle not in lowered:
                    continue
                dates = {match.group(0).strip() for match in DATE_RE.finditer(sentence)}
                if not dates:
                    continue
                entry = rules.setdefault(
                    chunk.doc_name, {"values": set(), "page": chunk.page, "excerpt": sentence}
                )
                entry["values"].update(dates)

        doc_values = {
            doc_name: {
                "values": sorted(entry["values"]),
                "page": entry["page"],
                "excerpt": entry["excerpt"],
            }
            for doc_name, entry in rules.items()
            if entry["values"]
        }
        if len(doc_values) < 2:
            return []
        if len({tuple(entry["values"]) for entry in doc_values.values()}) < 2:
            return []
        return [self._conflict_from_rules(topic, doc_values)]

    def _time_conflicts(
        self,
        chunks: list[DocumentChunk],
        domain_needles: tuple[str, ...],
        topic: str,
    ) -> list[Conflict]:
        rules: dict[str, dict] = {}
        for chunk in chunks:
            for sentence in sentence_split(chunk.content):
                lowered = sentence.lower()
                if not any(needle in lowered for needle in domain_needles):
                    continue
                times = {match.group(0).lower().replace(" ", "") for match in TIME_RE.finditer(sentence)}
                if not times:
                    continue
                entry = rules.setdefault(
                    chunk.doc_name, {"values": set(), "page": chunk.page, "excerpt": sentence}
                )
                entry["values"].update(times)
        doc_values = {
            doc_name: {
                "values": sorted(entry["values"]),
                "page": entry["page"],
                "excerpt": entry["excerpt"],
            }
            for doc_name, entry in rules.items()
            if entry["values"]
        }
        if len(doc_values) < 2:
            return []
        if len({tuple(entry["values"]) for entry in doc_values.values()}) < 2:
            return []
        return [self._conflict_from_rules(topic, doc_values)]

    @staticmethod
    def _conflict_from_rules(topic: str, doc_values: dict[str, dict]) -> Conflict:
        values = [
            {
                "value": " / ".join(entry["values"]),
                "doc_name": doc_name,
                "page": entry["page"],
                "excerpt": entry["excerpt"][:220],
            }
            for doc_name, entry in sorted(doc_values.items())
        ]
        return Conflict(
            topic=topic,
            summary=(
                f"{len(values)} documents state different rules for "
                f"{topic.lower()}. A human should confirm which policy currently applies."
            ),
            values=values,
        )
