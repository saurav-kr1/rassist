"""Fill one cell (paper x column) with every value the paper gives for it, each checked.

The reranker finds the likeliest sentences; the LLM lists the values each one states; then every value must be
printed there, have a fitting unit, and answer the column.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

from lattice.errors import StructuredOutputError
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.schema import Column
from lattice.retrieve.hybrid import Retriever
from lattice.retrieve.per_cell import column_query, find_evidence
from lattice.retrieve.sentences import find_candidates
from lattice.store.db import Store
from lattice.trust.fit import check_fit
from lattice.trust.quote import QuoteCheck, QuotePart, check_quote
from lattice.trust.units import Amount
from lattice.trust.value import find_value, numbers_with_unit

PROMPT_VERSION = "extract-v7"
MAX_READ = 6                           # sentences (with their neighbours) the LLM reads for one cell
MIN_READ = 2                           # read even if they look unlikely, before saying "not reported"
MAX_SOURCES = 3                        # places kept for one value
MAX_LISTED = 8                         # values from one sentence
MAX_NUMBERS = 4                        # numbers checked in a sentence where the LLM overlooked them
MAX_CONDITION_WORDS = 12
LINKING = {"a", "an", "and", "at", "by", "for", "from", "in", "of", "or", "the", "to", "under", "with"}
EMPTY = {"", "null", "none", "n/a"}

SYSTEM = (
    "You read one passage of a scientific paper and list the values it states for one table column. "
    "Copy each value exactly as printed: a number or a few words, not a sentence. unit: as printed, or null. "
    "condition: the words of the passage, copied exactly, that say when or for what this value holds, such as "
    "the method, material or rate (at most 8 words), or null. List only what the column asks for. If the passage states no such "
    "value, return an empty list. Never guess. A passage often states several: list each one separately, also those "
    "in a list or joined by 'and'."
)
AGAIN = ("\n\nAlready listed: {}\nRead the passage again. List only the other values it states for this column, "
         "or an empty list if there are none.")

# "Rao et al. [7] found ...": the sentence reports another paper.
CITES = re.compile(r"\bet al\b|\[\d+(?:\s*[-,–]\s*\d+)*\]")


class ListedValue(BaseModel):
    value: str
    unit: str | None
    condition: str | None


class ListedValues(BaseModel):
    values: list[ListedValue] = Field(max_length=MAX_LISTED)     # Ollama obeys this: it can't repeat itself forever


class Source(BaseModel):
    """One place in the paper that states a value."""
    check: QuoteCheck
    condition: str | None = None       # e.g. "at 45 °C, 1C charge", as printed

    @property
    def cites_other_work(self) -> bool:
        return bool(CITES.search(self.check.printed))


class CellValue(BaseModel):
    value: str                         # as printed
    unit: str | None = None
    amount: Amount | None = None       # in the column's unit, worked out by code
    sources: list[Source]              # best first

    @property
    def shown(self) -> str:
        """The value with its unit, for a person to read."""
        return f"{self.value} {self.unit}" if self.unit and self.unit not in self.value else self.value

    @property
    def pages(self) -> str:
        return ", ".join(dict.fromkeys(s.check.page_label for s in self.sources))

    @property
    def condition(self) -> str | None:
        return next((s.condition for s in self.sources if s.condition), None)

    @property
    def cites_other_work(self) -> bool:
        return all(s.cites_other_work for s in self.sources)


class Rejected(BaseModel):
    """A value the LLM listed that failed a check. Never shown as an answer."""
    value: str
    reason: str
    check: QuoteCheck


class Cell(BaseModel):
    doc_id: str
    column: str
    values: list[CellValue] = []       # checked values only
    rejected: list[Rejected] = []
    evidence: list[str] = []           # pages of the sentences the LLM read
    prompt_version: str = PROMPT_VERSION

    @property
    def status(self) -> Literal["quote_verified", "unverified", "not_reported"]:
        return "quote_verified" if self.values else "unverified" if self.rejected else "not_reported"

    def marks(self) -> list[tuple[str, list[QuotePart]]]:
        """(label, quote) for the highlighted copy: each quote once, however many values it gives."""
        labels: dict[str, tuple[list[str], list[QuotePart]]] = {}
        for value in self.values:
            for source in value.sources:
                labels.setdefault(source.check.printed, ([], source.check.parts))[0].append(value.shown)
        return [(f"{self.column}: {'; '.join(shown)}", parts) for shown, parts in labels.values()]


def build_prompt(column: Column, passage: str) -> str:
    spec = f"Column: {column.name}\nMeaning: {column.description}\n"
    if column.unit:
        spec += f"Usual unit: {column.unit}\n"
    return f"{spec}\nPassage: {passage}\n\nReturn the JSON object."


def extract_cell(llm: LLMProvider, retriever: Retriever, store: Store, doc_id: str, column: Column,
                 *, k: int = 8) -> Cell:
    if retriever.reranker is None:
        raise ValueError("extract_cell needs a retriever with a reranker")
    cell = Cell(doc_id=doc_id, column=column.name)
    hits = find_evidence(retriever, doc_id, column, k=k)
    found: dict[str, CellValue] = {}
    for c in find_candidates(column_query(column), hits, store, retriever.reranker, limit=MAX_READ, at_least=MIN_READ):
        quote = check_quote(store, doc_id, c.passage, page=c.page)
        if not quote.passed:
            continue
        cell.evidence.append(f"p{quote.page_label}")
        about = f"{column.name} {column.description}"
        listed = _list_values(llm, column, quote.printed)
        if not any(find_value(v.value, quote.printed) for v in listed):        # small models overlook some numbers
            listed += [ListedValue(value=number, unit=None, condition=None)
                       for number in numbers_with_unit(quote.printed, column.unit, about)[:MAX_NUMBERS]]
        listed += [ListedValue(value=group, unit=None, condition=None) for group in column.groups      # and some names
                   if find_value(group, quote.printed) and not any(find_value(group, v.value) for v in listed)]
        here = set()                                          # the LLM may list a value twice
        for item in listed:
            printed = find_value(item.value, quote.printed, unit=item.unit, expected=column.unit, about=about)
            if printed is None:
                cell.rejected.append(Rejected(value=item.value, reason="value not in quote", check=quote))
                continue
            value = CellValue(value=printed.text, unit=printed.unit, amount=printed.amount, sources=[])
            key = same_value_key(value.shown, column.name)
            known = found.get(key)
            if key in here or known and len(known.sources) >= MAX_SOURCES:
                continue
            here.add(key)
            problem = printed.problem or check_fit(llm, column, value.value, value.unit, quote.printed)
            if problem:
                cell.rejected.append(Rejected(value=value.shown, reason=problem, check=quote))
                continue
            source = Source(check=quote, condition=_printed_condition(item.condition, quote.printed))
            if known is None or len(value.value) > len(known.value):           # "immersion cooling" over "Immersion"
                value.sources = [source, *(known.sources if known else [])]
                found[key] = value
            else:
                known.sources.append(source)
    for value in found.values():
        value.sources.sort(key=lambda s: s.cites_other_work)
    cell.values = sorted(found.values(), key=lambda v: v.cites_other_work)      # the paper's own results first
    return cell


def _list_values(llm: LLMProvider, column: Column, passage: str) -> list[ListedValue]:
    """What the LLM lists. For words it is asked twice: small models often stop after the first of several."""
    prompt, listed = build_prompt(column, passage), []
    for _ in range(1 if column.kind == "quantity" else 2):
        ask = prompt + (AGAIN.format("; ".join(v.value for v in listed)) if listed else "")
        try:
            new = generate_json(llm, ask, ListedValues, system=SYSTEM, retries=1).values
        except StructuredOutputError:                         # one unreadable reply must not lose the other values
            break
        new = [v for v in new if v.value.strip().casefold() not in EMPTY]
        if not new:
            break
        listed += new
    return listed


def same_value_key(shown: str, column: str = "") -> str:
    """The same for "88.8 °C" and "88.8°C"; in a column "Cooling method" also for "Forced-air cooling" and "forced air"."""
    key = re.sub(r"(?<=\d),(?=\d{3})", "", shown.casefold())
    key = re.sub(r"(?<=[^\W\d])[-‐–](?=[^\W\d])", "", key)
    own = [w for w in key.split() if w not in column.casefold().split()]        # words that only repeat the column
    return "".join(own or key.split())


def _printed_condition(condition: str | None, quote: str) -> str | None:
    """The condition as printed. If the LLM reworded it, the longest part (3 words or more) that is printed."""
    words = (condition or "").split()
    if len(words) > MAX_CONDITION_WORDS:                      # a sentence, not a condition
        return None
    for length in range(len(words), 0, -1):
        if length < min(3, len(words)):
            break
        for i in range(len(words) - length + 1):
            if part := find_value(" ".join(words[i:i + length]).strip(" ,.;:"), quote):
                cut_short = length < len(words) and part.text.split()[-1].casefold() in LINKING
                return None if cut_short else part.text
    return None
