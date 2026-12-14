"""Deterministic, dependency-free text embeddings.

The helpdesk must work offline (no model downloads, no API keys) so the demo is
reproducible in a fresh container.  We use the hashing trick to turn token
counts (unigrams + bigrams) into a fixed-size, L2-normalised vector.  Cosine
similarity over these vectors gives a solid lexical signal for policy text,
where exact terms such as "75", "attendance" and "scholarship" matter.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

DEFAULT_DIM = 512

_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my",
    "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves", "please", "tell", "know", "want", "need", "according",
    "regarding", "related", "college", "campus", "student", "students",
    "policy", "policies", "rule", "rules", "information", "provide",
}

# Tokens may include decimal numbers, percentages and dotted identifiers.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.%][a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokenizer that keeps numbers and percentages."""
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def keywords(text: str) -> list[str]:
    """Unique content tokens in order of first appearance."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokenize(text):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _hash_index(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    raw = int(digest[:8], 16)
    index = raw % dim
    sign = 1.0 if (raw >> 8) & 1 else -1.0
    return index, sign


def embed(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """Embed text as a normalised hashed TF vector (unigrams + bigrams)."""
    tokens = tokenize(text)
    counts = Counter(tokens)
    vector = [0.0] * dim

    for token, count in counts.items():
        index, sign = _hash_index(token, dim)
        vector[index] += sign * (1.0 + math.log(count))

    for first, second in zip(tokens, tokens[1:], strict=False):
        index, sign = _hash_index(first + "|" + second, dim)
        vector[index] += 0.5 * sign

    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity for two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b, strict=False))
