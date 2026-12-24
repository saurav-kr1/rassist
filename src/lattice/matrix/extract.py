"""Fill one cell (paper x column): retrieve evidence, ask the LLM for JSON, check the quote, check the fit."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from lattice.ingest.models import page_label
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.schema import Column
from lattice.retrieve.hybrid import Hit, Retriever
from lattice.retrieve.per_cell import find_evidence
from lattice.store.db import Store
from lattice.trust.fit import check_fit
from lattice.trust.quote import QuoteCheck, check_quote
from lattice.trust.value import find_value

PROMPT_VERSION = "extract-v4"

SYSTEM = (
    "You extract one value from a scientific paper. Use only the numbered passages. "
    "Copy the quote exactly, word for word, from a single passage, and give that passage's page "
    "(the first one if it covers two pages). "
    "The value is the short answer itself, a number or a few words, copied from the quote "
    "exactly as printed: do not convert, round, translate or reword it. "
    "If the passages do not state the value, set not_reported to true and leave value, unit, "
    "condition, quote and page empty. Never guess."
)


def _require_all(schema: dict) -> None:
    schema["required"] = list(schema["properties"])      # else a small model skips fields, even the value


class CellAnswer(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all)

    # The LLM fills these in order: finding the quote first makes the value easier to get right.
    quote: str | None = None
    page: int | None = None
    value: str | None = None
    unit: str | None = None
    condition: str | None = None       # e.g. "at 45 °C, 1C charge"
    not_reported: bool = False

    @property
    def missing(self) -> str | None:
        """What an answer that claims to have found something left out."""
        if self.not_reported:
            return None
        return next((name for name in ("value", "quote") if not (getattr(self, name) or "").strip()), None)


class Cell(BaseModel):
    doc_id: str
    column: str
    answer: CellAnswer
    evidence: list[str]                # chunk ids shown to the LLM
    check: QuoteCheck | None = None
    status: Literal["quote_verified", "unverified", "not_reported"]   # verified = quote is real and value fits
    prompt_version: str = PROMPT_VERSION

    @property
    def shown(self) -> str:
        """The value with its unit, for a person to read."""
        if self.status == "not_reported":
            return "not reported"
        value, unit = self.answer.value or "?", self.answer.unit
        return f"{value} {unit}" if unit and unit not in value else value


def build_prompt(column: Column, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{n}] (page {page_label(h.chunk.pages)}{', ' + h.chunk.section if h.chunk.section else ''})\n{h.chunk.text}"
        for n, h in enumerate(hits, start=1))
    spec = f"Column: {column.name}\nMeaning: {column.description}\n"
    if column.unit:
        spec += f"Usual unit: {column.unit}. Give the number and unit as the paper prints them.\n"
    if column.allowed:
        kinds = ", ".join(a for a in column.allowed if a != "other")
        spec += f"Kinds of answer: {kinds}, or similar. Use the paper's own words.\n"
    return f"Passages:\n\n{passages}\n\n{spec}\nReturn the JSON object."


def extract_cell(llm: LLMProvider, retriever: Retriever, store: Store, doc_id: str, column: Column,
                 *, k: int = 5, rerank: bool = True) -> Cell:
    hits = find_evidence(retriever, doc_id, column, k=k, rerank=rerank)
    evidence = [h.chunk.chunk_id for h in hits]
    if not hits:
        return Cell(doc_id=doc_id, column=column.name, answer=CellAnswer(not_reported=True),
                    evidence=[], status="not_reported")

    prompt = build_prompt(column, hits)
    answer = generate_json(llm, prompt, CellAnswer, system=SYSTEM)
    if not answer.not_reported:
        answer, check = _verify(llm, store, doc_id, column, answer)
        if not check.passed:                              # ask once more, saying what was wrong
            again = generate_json(llm, prompt + _feedback(column, answer, check), CellAnswer, system=SYSTEM)
            if again.not_reported:
                if answer.missing:                        # nothing was found either time
                    answer = again
            elif (again.value, again.quote, again.page) != (answer.value, answer.quote, answer.page):
                again, check_again = _verify(llm, store, doc_id, column, again)
                if check_again.passed or answer.missing:
                    answer, check = again, check_again
    if answer.not_reported:
        return Cell(doc_id=doc_id, column=column.name, answer=answer, evidence=evidence,
                    status="not_reported")
    return Cell(doc_id=doc_id, column=column.name, answer=answer, evidence=evidence, check=check,
                status="quote_verified" if check.passed else "unverified")


def _verify(llm: LLMProvider, store: Store, doc_id: str, column: Column,
            answer: CellAnswer) -> tuple[CellAnswer, QuoteCheck]:
    """Check the answer against the paper. What passes is replaced by the paper's own characters."""
    check = check_quote(store, doc_id, answer.quote or "", value=answer.value, page=answer.page)
    if answer.missing:                                    # a real quote proves nothing without a value
        check.passed, check.reason = False, f"the AI gave no {answer.missing}"
    if not check.passed:
        return answer, check

    quote = check.printed
    found = find_value(answer.value, quote, unit=answer.unit, expected=column.unit,
                       about=f"{column.name} {column.description}")
    if found is None:
        check.passed, check.reason = False, "value not in quote"
        return answer, check
    condition = find_value(answer.condition, quote) if answer.condition else None
    answer = answer.model_copy(update={"quote": quote, "value": found.text, "unit": found.unit,
                                       "condition": condition.text if condition else None})
    problem = found.problem or check_fit(llm, column, answer.value, answer.unit, quote)
    if problem:
        check.passed, check.reason = False, problem
    return answer, check


def _feedback(column: Column, answer: CellAnswer, check: QuoteCheck) -> str:
    return (f"\n\nYour previous answer was value {answer.value!r} with quote {answer.quote!r}. It was rejected: "
            f"{check.reason}. Find the {column.name}{f' (in {column.unit})' if column.unit else ''} instead. "
            "It may be another part of the same sentence, or in another passage. Copy the value and the quote "
            "exactly as printed, or set not_reported to true.")
