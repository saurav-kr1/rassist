"""Find the sentences of the retrieved passages that most likely say what is asked. Fast: no LLM, only the reranker."""

import re

from pydantic import BaseModel

from lattice.ingest.chunker import BRIDGE_BREAK
from lattice.retrieve.hybrid import Hit
from lattice.retrieve.rerank import Reranker
from lattice.store.db import Store

# Reranker scores, chosen by looking at answerable and unanswerable questions on real papers: passages that
# answer score about -1 to 8, unrelated ones -5 to -11.
MIN_SCORE = -2.0
MAX_BELOW_BEST = 5.0
NEAR_SCORE = 0.0                          # a neighbouring sentence above this is about the question too
MAX_NEAR = 3                              # neighbours added on each side, at most
MAX_CHARS = 900                           # a longer answer is hard to check, and to read
POINTS_BACK = re.compile(r"(?:Its?|They|Their|This|These|Those|Such)\b")   # "Its pressure drop...": whose?
NEEDS_BEFORE = re.compile(POINTS_BACK.pattern + r"|(?:Nevertheless|However|Similarly|Likewise|In contrast|Otherwise)\b")
CONCLUDES = re.compile(r"(?:So|Thus|Therefore|Hence|Consequently|Overall)\b")
WHOLE = re.compile(r"[A-Z].{20,}[.!?;]", re.S)                      # not a heading, a list number or a cut-off end
CAPTION = re.compile(r"\b(?:Fig(?:ure)?s?|Table|Scheme)\.?\s*[A-Z]?\d+\s*[.:|]\s*$")        # just before a caption's text

ANNOUNCES = re.compile(r"\b(?:was|were|is|are) (?:also |then )?(?:investigated|studied|examined|analy[sz]ed|discussed)\.$")


class Candidate(BaseModel):
    """A likely answer that still has to be checked: text[start:end] of a page, or of a page-crossing sentence."""
    doc_id: str
    page: int
    text: str
    start: int
    end: int
    score: float
    crossing: bool = False

    @property
    def passage(self) -> str:
        return self.text[self.start:self.end]

    @property
    def before(self) -> str:
        """The two sentences ahead of it on the page."""
        ahead = [s for s in sentences(self.text) if s[1] <= self.start][-2:]
        return self.text[ahead[0][0]:ahead[-1][1]][-MAX_CHARS:] if ahead else ""


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of every sentence."""
    stops = list(BRIDGE_BREAK.finditer(text))
    return list(zip([0, *(m.end() for m in stops)], [*(m.start() for m in stops), len(text)]))


def is_whole(text: str, start: int, end: int) -> bool:
    return bool(WHOLE.fullmatch(text[start:end].strip())) and not CAPTION.search(text[:start])


def says_something(sentence: str) -> bool:
    return not ANNOUNCES.search(sentence.strip())             # "The effect of X was studied." answers nothing


def with_neighbours(text: str, start: int, end: int, question: str, reranker: Reranker) -> tuple[int, int]:
    """Grow text[start:end] over the sentences beside it that belong to the answer; new (start, end).

    Those are the sentences the reranker finds relevant and the ones tied to them by a word like "Its" or "However". After
    the answer, one other sentence may stand before "So, ...", so an argument isn't cut off before its conclusion.
    """
    spans = sentences(text)
    before = [s for s in spans if s[1] <= start][-MAX_NEAR:][::-1]                          # nearest first
    after = [s for s in spans if s[0] >= end][:MAX_NEAR]
    near = before + after
    scores = dict(zip(near, reranker.score(question, [text[a:b] for a, b in near])))

    for span in before:
        if not is_whole(text, *span) or not (scores[span] > NEAR_SCORE or NEEDS_BEFORE.match(text[start:end])):
            break
        start = span[0]
    skipped = 0
    for span in after:
        if not is_whole(text, *span) or skipped > 1:
            break
        sentence, near_enough = text[slice(*span)], scores[span] > NEAR_SCORE
        if CONCLUDES.match(sentence) and near_enough or not skipped and (near_enough or POINTS_BACK.match(sentence)):
            end, skipped = span[1], 0
        else:
            skipped += 1
    return start, end


def relevant(hits: list[Hit]) -> list[Hit]:
    """Only the passages the reranker thinks are about the question, however many that is."""
    if not hits or not hits[0].reranked:
        return hits                                           # other scores only give an order
    cutoff = max(MIN_SCORE, hits[0].score - MAX_BELOW_BEST)
    return [h for h in hits if h.score >= cutoff]


def find_candidates(question: str, hits: list[Hit], store: Store, reranker: Reranker, *, limit: int,
                    at_least: int = 0) -> list[Candidate]:
    """The likeliest sentences of the passages, each with its neighbours, best first: at most `limit`.

    `at_least` of them are returned even if they score low, for when missing something is worse than reading more.
    """
    found: dict[tuple, Candidate] = {}
    pages: dict[str, dict[int, str]] = {}
    for chunk in (h.chunk for h in hits):
        doc_id, page = chunk.doc_id, chunk.page_no
        if len(chunk.pages) > 1:                              # a sentence that runs over the page break
            found[doc_id, page, -1] = Candidate(doc_id=doc_id, page=page, text=chunk.text, start=0,
                                                end=len(chunk.text), score=0, crossing=True)
            continue
        if doc_id not in pages:
            pages[doc_id] = {p.page_no: p.norm_text for p in store.pages(doc_id)}
        text = pages[doc_id][page]                            # not the chunk's own text: it can cut sentences
        for a, b in sentences(text):
            if a < chunk.end and b > chunk.start and b - a <= MAX_CHARS and is_whole(text, a, b) and says_something(text[a:b]):
                found[doc_id, page, a] = Candidate(doc_id=doc_id, page=page, text=text, start=a, end=b, score=0)

    likely = list(found.values())
    for c, score in zip(likely, reranker.score(question, [c.passage for c in likely])):
        c.score = score
    best = max((c.score for c in likely), default=0.0)
    likely.sort(key=lambda c: -c.score)
    likely = [c for n, c in enumerate(likely) if n < at_least or c.score >= max(MIN_SCORE, best - MAX_BELOW_BEST)]

    grown: list[Candidate] = []
    for c in likely:
        if any(_overlap(c, g) for g in grown):                # already part of a better one
            continue
        if not c.crossing:
            start, end = with_neighbours(c.text, c.start, c.end, question, reranker)
            if end - start <= MAX_CHARS:
                c = c.model_copy(update={"start": start, "end": end})
        for other in [g for g in grown if _overlap(c, g)]:    # join them, so no line is shown twice
            start, end = min(c.start, other.start), max(c.end, other.end)
            if end - start <= MAX_CHARS:
                other.start, other.end = start, end
                break
            if other.start <= c.start:                        # too long together: keep them apart
                c.start = other.end
            else:
                c.end = other.start
        else:
            grown.append(c)

    for c, score in zip(grown, reranker.score(question, [c.passage for c in grown])):
        c.score = max(c.score, score)                         # the whole passage can say more than its best sentence
    grown.sort(key=lambda c: -c.score)

    # The best of every paper gets its turn, so one paper can't crowd out the others.
    first = list({c.doc_id: c for c in reversed(grown)}.values())
    chosen = sorted(first, key=lambda c: -c.score) + [c for c in grown if c not in first]
    return sorted(chosen[:limit], key=lambda c: -c.score)


def _overlap(a: Candidate, b: Candidate) -> bool:
    if (a.doc_id, a.page) != (b.doc_id, b.page) or a.crossing != b.crossing:
        return False
    return a.start < b.end and b.start < a.end
