"""Library-level question -> short answer citing numbered passages, with a citation guard."""

import re

from pydantic import BaseModel

from lattice.llm.base import LLMProvider
from lattice.retrieve.hybrid import Retriever
from lattice.store.db import Store

SYSTEM = (
    "Answer the question using only the numbered passages. After each sentence, cite the passages "
    "that support it, like [1] or [2][3]. Cite only the passage numbers you were given. "
    "If the passages do not contain the answer, reply exactly: NOT FOUND"
)
CITATION = re.compile(r"\[(\d+)\]")


class Source(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    page_no: int
    text: str


class Answer(BaseModel):
    text: str
    found: bool
    sources: list[Source]
    cited: list[int] = []                 # passage numbers the answer actually cites
    removed_citations: list[int] = []     # citations the guard removed because no such passage was given


def build_prompt(question: str, sources: list[Source]) -> str:
    passages = "\n\n".join(f"[{s.n}] {s.title}, page {s.page_no}\n{s.text}" for s in sources)
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def invalid_citations(text: str, n_sources: int) -> list[int]:
    return sorted({int(c) for c in CITATION.findall(text) if not 1 <= int(c) <= n_sources})


def answer_question(question: str, retriever: Retriever, store: Store, llm: LLMProvider,
                    *, k: int = 5, rerank: bool = True) -> Answer:
    hits = retriever.search(question, k=k, mode="hybrid", rerank=rerank)
    if not hits:
        return Answer(text="No indexed passage matches this question.", found=False, sources=[])

    titles = {}
    sources = []
    for n, hit in enumerate(hits, start=1):
        doc_id = hit.chunk.doc_id
        if doc_id not in titles:
            titles[doc_id] = (store.document(doc_id) or {}).get("title", doc_id)
        sources.append(Source(n=n, chunk_id=hit.chunk.chunk_id, doc_id=doc_id, title=titles[doc_id],
                              page_no=hit.chunk.page_no, text=hit.chunk.text))

    prompt = build_prompt(question, sources)
    text = llm.generate(prompt, system=SYSTEM, temperature=0.0).text.strip()
    bad = invalid_citations(text, len(sources))
    if bad:                                          # one retry, telling the model what went wrong
        retry = f"{prompt}\n\nOnly passages 1 to {len(sources)} exist. Do not cite {bad}."
        text = llm.generate(retry, system=SYSTEM, temperature=0.0).text.strip()
        bad = invalid_citations(text, len(sources))
        for n in bad:                                # guard: never show a citation we can't back
            text = text.replace(f"[{n}]", "")

    found = not text.upper().startswith("NOT FOUND")
    cited = sorted({int(c) for c in CITATION.findall(text)})
    return Answer(text=text, found=found, sources=sources if found else [], cited=cited,
                  removed_citations=bad)
