"""Page text -> chunks of about `max_tokens` tokens, split at sentence ends.

Rules: a chunk never crosses a page (so its page number is exact), a new section
starts a new chunk, and consecutive chunks in a section overlap by about
`overlap` tokens so a fact split across a boundary is still found whole.
The one exception is a bridge chunk: a single sentence that starts on one page and
ends on the next, stored under the page where it starts.
Tokens are counted by the embedding model's own tokenizer, because bge-small
silently ignores everything after 512 tokens.
"""

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from lattice.ingest.models import BBox, Chunk, PageText, Span
from lattice.ingest.sections import section_of

TokenCounter = Callable[[str], int]
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")

# Bridges. A full stop after these is not a sentence end: "Fig. 3", "Rao et al. [7]".
NOT_ABBREVIATION = r"(?<!\bFig\.)(?<!\bFigs\.)(?<!\bEq\.)(?<!\bRef\.)(?<!\bal\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
BRIDGE_BREAK = re.compile(NOT_ABBREVIATION + SENTENCE_BREAK.pattern)
FINISHED = re.compile(r"[.!?:]" + NOT_ABBREVIATION + r"[\"')\]]*$")
CAPTION_OR_NOTE = re.compile(r"(?:fig(?:ure)?s?|table|scheme)\b\.?\s*[A-Z]?\d+\s*[.:|]\s+\S|(?:\^\()?[*†‡§¶]", re.I)
NUMBERED_HEADING = re.compile(r"\d+\.(?:\d+\.?)*\s+[A-Z][A-Za-z]")
NEW_SENTENCE = re.compile(r"[A-Z][a-z]|A ")                       # "However", but not "LFP" or "1,800"
EXPECTS_MORE = re.compile(
    r"(?:[,-]|\b(?:a|an|the|of|in|on|at|to|for|and|or|by|with|from|than|as|that|is|are|was|were|using))$")
SIZE_TOLERANCE = 0.4                                              # points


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


def _running_text(pages: list[PageText]) -> list[list[Span]]:
    """Per page, the blocks of the main text: no captions, tables, footnotes, headings or page headers."""
    sizes: Counter[float] = Counter()
    seen: Counter[str] = Counter()

    def signature(page: PageText, span: Span) -> str:
        return re.sub(r"\d+", "#", page.norm_text[span.start:span.end])

    for page in pages:
        for span in page.spans:
            sizes[span.size] += span.end - span.start
        seen.update({signature(page, span) for span in page.spans})
    body_size = sizes.most_common(1)[0][0] if sizes else 0

    def is_body(page: PageText, span: Span) -> bool:
        text = page.norm_text[span.start:span.end]
        return (abs(span.size - body_size) <= SIZE_TOLERANCE
                and seen[signature(page, span)] < 3                # "Rao et al. 5" on every other page
                and not CAPTION_OR_NOTE.match(text) and not NUMBERED_HEADING.match(text)
                and section_of(text) is None)

    return [[span for span in page.spans if is_body(page, span)] for page in pages]


def _bridge(doc_id: str, page: PageText, last: Span, following: PageText, first: Span,
            count: TokenCounter, max_tokens: int) -> Chunk | None:
    """The sentence running from block `last` on `page` into block `first` on the next page, if there is one."""
    last_text = page.norm_text[last.start:last.end].rstrip()
    tail = BRIDGE_BREAK.split(last_text)[-1]
    head = BRIDGE_BREAK.split(following.norm_text[first.start:first.end].strip())[0]
    if not tail or not head or FINISHED.search(tail):
        return None
    if not re.search(r"\b[a-z]{4,}\b", last_text):                # an equation, not a sentence
        return None
    if NEW_SENTENCE.match(head) and not EXPECTS_MORE.search(tail):
        return None                                               # a new paragraph, not the rest of this one

    tail_words, head_words = tail.split(), head.split()

    def joined() -> str:
        left, right = " ".join(tail_words), " ".join(head_words)
        if re.search(r"[A-Za-z]-$", left) and right[0].islower():     # "tempera-" + "ture"
            return left[:-1] + right
        return f"{left} {right}"

    while count(joined()) > max_tokens:                           # keep the words nearest the page break
        if len(tail_words) == len(head_words) == 1:
            return None
        if len(tail_words) >= len(head_words):
            tail_words.pop(0)
        else:
            head_words.pop()

    end = last.start + len(last_text)
    text = joined()
    return Chunk(chunk_id=f"{doc_id}:p{page.page_no}:b", doc_id=doc_id, page_no=page.page_no,
                 section=last.section, start=end - len(" ".join(tail_words)), end=end, text=text,
                 n_tokens=count(text), bboxes=[last.bbox])


def chunk_pages(doc_id: str, pages: list[PageText], count: TokenCounter = approx_tokens,
                max_tokens: int = 400, overlap: int = 60) -> list[Chunk]:
    chunks, text = [], _running_text(pages)
    for i, page in enumerate(pages):
        chunks += chunk_page(doc_id, page, count, max_tokens, overlap)
        following = pages[i + 1] if i + 1 < len(pages) else None
        if following and following.page_no == page.page_no + 1 and text[i] and text[i + 1]:
            bridge = _bridge(doc_id, page, text[i][-1], following, text[i + 1][0], count, max_tokens)
            if bridge:
                chunks.append(bridge)
    return chunks
