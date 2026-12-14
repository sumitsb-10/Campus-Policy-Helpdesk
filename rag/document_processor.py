"""PDF extraction and chunking for the policy RAG pipeline."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

import pymupdf

from models import DocumentChunk

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "attendance": (
        "attendance", "absent", "condonation", "detention", "shortage",
        "75%", "75 %", "70%", "70 %", "65%", "65 %",
    ),
    "exams": (
        "examination", "exam", "revaluation", "re-totalling", "retotalling",
        "result", "marks", "grade", "supplementary", "backlog",
        "internal assessment", "cat", "fat", "semester", "credits",
    ),
    "library": (
        "library", "book bank", "borrow", "renewal", "periodical", "journal",
        "reading room", "librarian", "books",
    ),
    "scholarship": (
        "scholarship", "nsp", "merit", "income certificate", "caste certificate",
        "fee reimbursement", "sc/st", "ebc",
    ),
    "hostel": (
        "hostel", "mess", "warden", "curfew", "accommodation", "warden",
    ),
    "fees": (
        "fee", "receipt", "late fee", "refund", "bus pass", "payment",
    ),
    "discipline": (
        "ragging", "discipline", "dress code", "identity card", "id card",
        "mobile phone", "code of conduct",
    ),
}

_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_HEADER_RE = re.compile(r"^(?:handbook\s*)?20\d{2}\s*[-–]\s*20?\d{2}$", re.IGNORECASE)
_ABBREVIATIONS = {
    "rs.", "dr.", "mr.", "mrs.", "ms.", "no.", "prof.", "sr.", "jr.",
    "vs.", "etc.", "e.g.", "i.e.", "fig.", "approx.",
}


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return True
    if not stripped.endswith((".", "!", "?", ":", ";")):
        return False
    return stripped.split()[-1].lower() not in _ABBREVIATIONS


def _page_text(page: pymupdf.Page) -> str:
    """Extract text block-by-block and rebuild paragraphs across line blocks.

    PyMuPDF often emits one block per rendered line. Blocks that share a column,
    sit immediately below each other, and end without sentence punctuation are
    joined back into a paragraph. This keeps two-column layouts coherent and
    prevents sentences from being cut at every PDF line wrap.
    """
    pieces: list[tuple[float, float, float, float, str]] = []
    for block in page.get_text("blocks", sort=True):
        if len(block) < 7 or block[6] != 0:  # 0 = text block, 1 = image
            continue
        text = " ".join(str(block[4]).split())
        if text:
            pieces.append((float(block[0]), float(block[1]), float(block[2]), float(block[3]), text))

    paragraphs: list[str] = []
    previous: tuple[float, float, float, float, str] | None = None
    for x0, y0, x1, y1, text in pieces:
        if previous is not None:
            px0, _, _, py1, previous_text = previous
            same_column = abs(x0 - px0) <= 30
            adjacent = -2 <= y0 - py1 <= 10
            if same_column and adjacent and not _ends_sentence(previous_text):
                paragraphs[-1] = paragraphs[-1] + " " + text
                previous = (px0, y0, x1, y1, paragraphs[-1])
                continue
        paragraphs.append(text)
        previous = (x0, y0, x1, y1, text)

    return "\n\n".join(paragraphs)


def clean_text(text: str) -> str:
    """Normalise PDF text: collapse padding, drop layout noise lines."""
    text = text.replace("\u00a0", " ")
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        # Drop vertical-letter artefacts, separator-only lines, and demo footers.
        letters = [ch for ch in line if ch.isalpha()]
        if len(line) <= 2:
            continue
        if letters and len(letters) / len(line) < 0.35 and len(line) < 40:
            continue
        if re.fullmatch(r"[.\-_=~*•·\s]+", line):
            continue
        if line.isdigit():
            continue
        if _PAGE_HEADER_RE.match(line):
            continue
        if "synthetic sample document generated" in line.lower():
            continue
        lines.append(line)
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def extract_pages(
    pdf_source: str | Path | bytes,
    display_name: str | None = None,
) -> list[tuple[int, str]]:
    """Extract cleaned text for every page that contains text.

    Accepts a path or raw PDF bytes. Returns a list of (page_number, text)
    tuples with 1-based page numbers. Raises ValueError when the PDF is
    unreadable or has no extractable text (e.g. a scan).
    """
    if isinstance(pdf_source, (bytes, bytearray)):
        label = display_name or "uploaded PDF"
        try:
            document = pymupdf.open(stream=bytes(pdf_source), filetype="pdf")
        except Exception as exc:
            raise ValueError(f"'{label}' is not a readable PDF.") from exc
    else:
        path = Path(pdf_source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        label = display_name or path.name
        try:
            document = pymupdf.open(path)
        except Exception as exc:
            raise ValueError(f"'{label}' is not a readable PDF.") from exc

    pages: list[tuple[int, str]] = []
    with document:
        for index in range(document.page_count):
            page = document[index]
            cleaned = clean_text(_page_text(page))
            if len(cleaned) >= 20:
                pages.append((index + 1, cleaned))

    total_chars = sum(len(text) for _, text in pages)
    if total_chars < 100:
        raise ValueError(
            f"'{label}' appears to be a scanned/image-only PDF. "
            "OCR is not supported; please upload a text-based PDF."
        )
    return pages


def _split_units(text: str) -> list[str]:
    """Split a page into sentence/bullet-sized units for packing."""
    units: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Split at sentence boundaries, but keep abbreviations such as "Rs.".
        parts = re.split(r"(?<=[.!?;:])\s+", paragraph)
        sentences: list[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if sentences and sentences[-1].rstrip().lower().endswith(
                tuple(_ABBREVIATIONS)
            ):
                sentences[-1] = sentences[-1] + " " + part
            else:
                sentences.append(part)
        units.extend(sentences)
    return units


def chunk_page(
    text: str,
    doc_name: str,
    page: int,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Pack page text into overlapping character-bounded chunks."""
    units = _split_units(text)
    chunks: list[DocumentChunk] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        content = "\n".join(current).strip()
        if len(content) >= 40:
            index = len(chunks)
            chunk_id = hashlib.md5(
                f"{doc_name}|{page}|{index}|{content[:80]}".encode()
            ).hexdigest()[:16]
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_name=doc_name,
                    page=str(page),
                    content=content,
                )
            )
        # Keep trailing units for overlap.
        if overlap > 0 and current:
            tail: list[str] = []
            tail_len = 0
            for unit in reversed(current):
                if tail_len + len(unit) > overlap:
                    break
                tail.insert(0, unit)
                tail_len += len(unit) + 1
            current = tail
            current_len = sum(len(unit) + 1 for unit in current)
        else:
            current = []
            current_len = 0

    for unit in units:
        if len(unit) > chunk_size:
            # Hard-split an overlong unit (tables, run-on text).
            for start in range(0, len(unit), chunk_size):
                piece = unit[start : start + chunk_size]
                if current:
                    flush()
                current = [piece]
                current_len = len(piece)
                flush()
            continue

        if current_len + len(unit) + 1 > chunk_size and current:
            flush()

        if len(unit) >= 40 or current:
            current.append(unit)
            current_len += len(unit) + 1

        if current_len >= chunk_size:
            flush()

    flush()
    return chunks


def detect_domains(text: str) -> list[str]:
    """Return policy domains mentioned in a text passage."""
    lowered = text.lower()
    found = [
        domain
        for domain, needles in DOMAIN_KEYWORDS.items()
        if any(needle in lowered for needle in needles)
    ]
    return found


def process_pdf(
    pdf_source: str | Path | bytes,
    doc_name: str | None = None,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Extract, clean, and chunk a PDF path or in-memory PDF into chunks."""
    if isinstance(pdf_source, (bytes, bytearray)):
        name = doc_name or "uploaded document"
        pages = extract_pages(pdf_source, display_name=f"{name}.pdf")
    else:
        path = Path(pdf_source)
        name = doc_name or path.stem
        pages = extract_pages(path)
    chunks: list[DocumentChunk] = []
    for page_number, text in pages:
        chunks.extend(
            chunk_page(
                text=text,
                doc_name=name,
                page=page_number,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    if not chunks:
        raise ValueError(f"No usable text chunks could be produced from '{name}'.")
    return chunks


def process_many(paths: Iterable[str | Path]) -> dict[str, list[DocumentChunk]]:
    """Process several PDFs, keyed by document name."""
    return {Path(path).stem: process_pdf(path) for path in paths}
