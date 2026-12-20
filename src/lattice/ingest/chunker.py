"""Page text -> chunks of about `max_tokens` tokens, split at sentence ends.

Rules: a chunk never crosses a page (so its page number is exact), a new section
starts a new chunk, and consecutive chunks in a section overlap by about
`overlap` tokens so a fact split across a boundary is still found whole.
Tokens are counted by the embedding model's own tokenizer, because bge-small
silently ignores everything after 512 tokens.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from lattice.ingest.models import BBox, Chunk, PageText

TokenCounter = Callable[[str], int]
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def approx_tokens(text: str) -> int:
    """Rough token count (words and punctuation x 1.2). Used in tests and when no model is loaded."""
    return math.ceil(len(re.findall(r"\w+|[^\w\s]", text)) * 1.2)


@dataclass
class Unit:                      # one sentence (or piece of a very long sentence)
    start: int
    end: int
    section: str | None
    bbox: BBox
    tokens: int


def _sentences(page: PageText, count: TokenCounter, max_tokens: int) -> list[Unit]:
    units = []
    for span in page.spans:
        text = page.norm_text[span.start:span.end]
        bounds, prev = [], 0
        for m in SENTENCE_BREAK.finditer(text):
            bounds.append((prev, m.start()))
            prev = m.end()
        bounds.append((prev, len(text)))
        for s, e in bounds:
            if s >= e:
                continue
            start, end = span.start + s, span.start + e
            tokens = count(page.norm_text[start:end])
            if tokens <= max_tokens:
                units.append(Unit(start, end, span.section, span.bbox, tokens))
                continue
            # A "sentence" longer than a chunk (tables, lists): cut it into equal word runs.
            words = list(re.finditer(r"\S+", page.norm_text[start:end]))
            pieces = math.ceil(tokens / max_tokens) + 1
            size = math.ceil(len(words) / pieces)
            for k in range(0, len(words), size):
                group = words[k:k + size]
                ps, pe = start + group[0].start(), start + group[-1].end()
                units.append(Unit(ps, pe, span.section, span.bbox, count(page.norm_text[ps:pe])))
    return units


def chunk_page(
    doc_id: str,
    page: PageText,
    count: TokenCounter = approx_tokens,
    max_tokens: int = 400,
    overlap: int = 60,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Unit] = []

    def emit() -> None:
        start, end = current[0].start, current[-1].end
        text = page.norm_text[start:end]
        boxes = list(dict.fromkeys(u.bbox for u in current))      # unique, in order
        chunks.append(Chunk(
            chunk_id=f"{doc_id}:p{page.page_no}:c{len(chunks)}",
            doc_id=doc_id, page_no=page.page_no, section=current[0].section,
            start=start, end=end, text=text, n_tokens=count(text), bboxes=boxes,
        ))

    for unit in _sentences(page, count, max_tokens):
        size = sum(u.tokens for u in current)
        new_section = current and unit.section != current[-1].section
        if current and (size + unit.tokens > max_tokens or new_section):
            emit()
            tail: list[Unit] = []
            if not new_section:                                   # carry the last sentences over
                for u in reversed(current):
                    if sum(t.tokens for t in tail) + u.tokens > overlap:
                        break
                    tail.insert(0, u)
            if sum(t.tokens for t in tail) + unit.tokens > max_tokens:
                tail = []
            current = tail
        current.append(unit)
    if current:
        emit()
    return chunks


def chunk_pages(doc_id: str, pages: list[PageText], count: TokenCounter = approx_tokens,
                max_tokens: int = 400, overlap: int = 60) -> list[Chunk]:
    return [c for page in pages for c in chunk_page(doc_id, page, count, max_tokens, overlap)]
