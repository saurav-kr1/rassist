"""Fill one cell (paper x column): retrieve evidence, ask the LLM for JSON, check the quote."""

from typing import Literal

from pydantic import BaseModel

from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.schema import Column
from lattice.retrieve.hybrid import Hit, Retriever
from lattice.retrieve.per_cell import find_evidence
from lattice.store.db import Store
from lattice.trust.quote import QuoteCheck, check_quote

PROMPT_VERSION = "extract-v1"

SYSTEM = (
    "You extract one value from a scientific paper. Use only the numbered passages. "
    "Copy the quote exactly, word for word, from a single passage, and give that passage's page. "
    "If the passages do not state the value, set not_reported to true and leave value, unit, "
    "condition, quote and page empty. Never guess."
)


class CellAnswer(BaseModel):
    value: str | None = None
    unit: str | None = None
    condition: str | None = None       # e.g. "at 45 °C, 1C charge"
    quote: str | None = None
    page: int | None = None
    not_reported: bool = False


class Cell(BaseModel):
    doc_id: str
    column: str
    answer: CellAnswer
    evidence: list[str]                # chunk ids shown to the LLM
    check: QuoteCheck | None = None
    status: Literal["quote_verified", "unverified", "not_reported"]
    prompt_version: str = PROMPT_VERSION


def build_prompt(column: Column, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{n}] (page {h.chunk.page_no}{', ' + h.chunk.section if h.chunk.section else ''})\n{h.chunk.text}"
        for n, h in enumerate(hits, start=1))
    spec = f"Column: {column.name}\nMeaning: {column.description}\n"
    if column.unit:
        spec += f"Report the value in {column.unit} if the paper allows it.\n"
    if column.allowed:
        spec += f"Allowed values: {', '.join(column.allowed)}\n"
    return f"Passages:\n\n{passages}\n\n{spec}\nReturn the JSON object."


def extract_cell(llm: LLMProvider, retriever: Retriever, store: Store, doc_id: str, column: Column,
                 *, k: int = 5, rerank: bool = True) -> Cell:
    hits = find_evidence(retriever, doc_id, column, k=k, rerank=rerank)
    evidence = [h.chunk.chunk_id for h in hits]
    if not hits:
        return Cell(doc_id=doc_id, column=column.name, answer=CellAnswer(not_reported=True),
                    evidence=[], status="not_reported")

    answer = generate_json(llm, build_prompt(column, hits), CellAnswer, system=SYSTEM)
    if answer.not_reported or not answer.quote:
        return Cell(doc_id=doc_id, column=column.name, answer=answer, evidence=evidence,
                    status="not_reported")

    check = check_quote(store, doc_id, answer.quote, value=answer.value, page=answer.page)
    return Cell(doc_id=doc_id, column=column.name, answer=answer, evidence=evidence, check=check,
                status="quote_verified" if check.passed else "unverified")
