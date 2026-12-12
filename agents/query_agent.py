"""Query Agent: identifies the policy domain and prepares the search query."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.document_processor import DOMAIN_KEYWORDS
from rag.embeddings import keywords

# Ordered so ties fall to the most common helpdesk topic first.
DOMAIN_PRIORITY = [
    "attendance",
    "scholarship",
    "library",
    "exams",
    "hostel",
    "fees",
    "discipline",
]

DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "attendance": (
        "attendance", "absent", "absence", "condonation", "detained",
        "detention", "shortage", "minimum attendance", "attendance requirement",
        "attendance percentage", "attend classes", "75%", "70%", "65%",
    ),
    "scholarship": (
        "scholarship", "scholarships", "nsp", "merit", "income certificate",
        "caste certificate", "fee reimbursement", "merit scholarship",
        "scholarship deadline", "ebc", "obc", "sc/st",
    ),
    "library": (
        "library", "librarian", "book", "books", "borrow", "borrowed",
        "renew", "renewal", "periodical", "periodicals", "journal", "journals",
        "reading room", "library timing", "library hours", "late fee",
    ),
    "exams": (
        "exam", "exams", "examination", "revaluation", "re-totalling",
        "retotalling", "result", "results", "marks", "grade", "grades",
        "cgpa", "supplementary", "backlog", "internal assessment",
        "end exam", "pass marks", "pass criteria", "credits",
    ),
    "hostel": (
        "hostel", "hostels", "mess", "warden", "curfew", "accommodation",
        "hostel leave", "mess fee", "mess menu", "visitor", "visitors",
    ),
    "fees": (
        "fee", "fees", "payment", "payments", "receipt", "receipts", "refund",
        "tuition", "bus pass", "late fee", "fee payment", "fee receipt",
        "fine", "fines", "penalty", "penalties", "charges",
    ),
    "discipline": (
        "ragging", "discipline", "dress code", "identity card", "id card",
        "mobile phone", "code of conduct", "prohibited", "fine", "fines",
        "penalty", "penalties",
    ),
}

DOMAIN_EXPANSIONS: dict[str, str] = {
    "attendance": "minimum attendance percentage mandatory condonation detention",
    "scholarship": "scholarship deadline income limit merit eligibility",
    "library": "library timings borrowing renewal late fee books",
    "exams": "examination revaluation results marks pass criteria credits",
    "hostel": "hostel warden curfew mess leave accommodation",
    "fees": "fee payment receipt late fee refund bus pass",
    "discipline": "discipline dress code identity card ragging conduct",
    "general": "",
}

_GENERIC_TERMS = {
    "what", "which", "when", "where", "how", "many", "much", "does",
    "can", "the", "for", "from", "with", "about", "please", "provide",
    "information", "details", "explain", "describe", "give", "there",
    "here", "this", "that", "these", "those", "according", "college",
    "campus", "student", "students", "policy", "policies", "rule", "rules",
    "required", "require", "requirement", "allowed", "allow", "need",
    "know", "tell", "want", "last", "minimum",
}

_PERCENT_RE = re.compile(r"\b\d{1,3}\s*%")


@dataclass
class QueryAnalysis:
    """Structured output of the Query Agent."""

    original_query: str
    domain: str
    secondary_domains: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    search_query: str = ""
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "domain": self.domain,
            "secondary_domains": self.secondary_domains,
            "keywords": self.keywords,
            "search_query": self.search_query,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


def _term_present(term: str, text: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


class QueryAgent:
    """Classifies a question into a policy domain and builds a search query."""

    name = "Query Agent"
    role = "Understands the request and routes it to the right policy domain"

    def analyze(self, query: str) -> QueryAnalysis:
        query = (query or "").strip()
        if not query:
            raise ValueError("Query must not be empty.")

        lowered = query.lower()
        scores: dict[str, float] = {}
        matched_terms: dict[str, list[str]] = {}

        for domain in DOMAIN_PRIORITY:
            score = 0.0
            hits: list[str] = []
            for term in DOMAIN_TERMS[domain]:
                if _term_present(term, lowered):
                    weight = 2.0 if (" " in term or "%" in term) else 1.0
                    score += weight
                    hits.append(term)
            # Percentage mention strongly suggests attendance.
            if domain == "attendance" and _PERCENT_RE.search(lowered):
                score += 1.5
                hits.append("% value")
            if score:
                scores[domain] = score
                matched_terms[domain] = hits

        if scores:
            best_score = max(scores.values())
            ordered = sorted(
                scores,
                key=lambda domain: (scores[domain], -DOMAIN_PRIORITY.index(domain)),
                reverse=True,
            )
            primary = ordered[0]
            secondary = [
                domain
                for domain in ordered[1:]
                if scores[domain] >= max(1.0, best_score * 0.5)
            ][:2]
            confidence = min(
                0.97,
                0.52 + 0.08 * best_score + 0.05 * (best_score - scores[ordered[1]])
                if len(ordered) > 1
                else 0.52 + 0.08 * best_score,
            )
            matched = ", ".join(matched_terms[primary][:4])
            reasoning = f"Matched {primary} terms: {matched}."
            if secondary:
                reasoning += f" Secondary domain hints: {', '.join(secondary)}."
        else:
            primary = "general"
            secondary = []
            confidence = 0.25
            reasoning = (
                "No explicit policy-domain terms were found; treating the request "
                "as general and requiring evidence before answering."
            )

        content_terms = [
            term
            for term in keywords(query)
            if term not in _GENERIC_TERMS and len(term) >= 3
        ]
        expansion = DOMAIN_EXPANSIONS.get(primary, "")
        search_query = " ".join(part for part in (query, expansion) if part)

        return QueryAnalysis(
            original_query=query,
            domain=primary,
            secondary_domains=secondary,
            keywords=content_terms,
            search_query=search_query,
            confidence=round(confidence, 2),
            reasoning=reasoning,
        )
