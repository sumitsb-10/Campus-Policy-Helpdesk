"""Shared agent primitives."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Periods that do not end a sentence. Kept local to avoid an import cycle with
# the document processor.
_ABBREVIATION_RE = re.compile(
    r"(?i)(?<!\w)(e\.g|i\.e|rs|dr|mr|mrs|ms|prof|sr|jr|vs|no|etc|fig|approx)\."
)
_ABBREVIATION_MARK = "\u2024"


@dataclass
class AgentStep:
    """One entry in the visible agent collaboration trace."""

    agent: str
    role: str
    status: str
    summary: str
    details: dict = field(default_factory=dict)
    duration_ms: int = 0

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "role": self.role,
            "status": self.status,
            "summary": self.summary,
            "details": self.details,
            "duration_ms": self.duration_ms,
        }


def split_sentences(text: str, min_length: int = 0) -> list[str]:
    """Split text into sentences, protecting abbreviations and decimal points.

    Abbreviations such as ``Rs. 500`` must not create a sentence boundary, or
    the fee amount becomes a fragment that no agent can use as evidence.
    """
    protected = _ABBREVIATION_RE.sub(
        lambda match: match.group(1).replace(".", _ABBREVIATION_MARK)
        + _ABBREVIATION_MARK,
        text,
    )
    pieces = re.split(r"(?<=[.!?])\s+|\n+", protected)
    out: list[str] = []
    for piece in pieces:
        piece = " ".join(piece.replace(_ABBREVIATION_MARK, ".").split())
        if len(piece) >= min_length:
            out.append(piece)
    return out


def sentence_split(text: str) -> list[str]:
    """Split policy text into substantial sentences for answer extraction."""
    return split_sentences(text, min_length=25)


def token_match(token_a: str, token_b: str, min_prefix: int = 4) -> bool:
    """Fuzzy token equality via common prefix (fee/fees, apply/applications)."""
    if token_a == token_b:
        return True
    prefix = 0
    for a, b in zip(token_a, token_b, strict=False):
        if a != b:
            break
        prefix += 1
    return prefix >= min_prefix and prefix >= min(len(token_a), len(token_b)) - 2


def overlap_ratio(needles: set[str], haystack_terms: set[str]) -> float:
    """Fraction of needles that fuzzy-match any haystack term."""
    needles = {term for term in needles if len(term) >= 2}
    if not needles:
        return 0.0
    matched = 0
    for needle in needles:
        if any(token_match(needle, term) for term in haystack_terms):
            matched += 1
    return matched / len(needles)
