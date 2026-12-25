"""Fit check: does the value answer the column? A real quote can still hold the wrong kind of answer,
such as "88.8 °C" under "Cooling method"."""

from pydantic import BaseModel

from lattice.errors import StructuredOutputError
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.schema import Column

SYSTEM = (
    "You check one cell of a table about scientific papers. Decide whether the value is an answer to the column. "
    "First say in a few words what the value is, according to the quote (value_is). Then set fits to true only if "
    "that is the kind of thing the column asks for. A temperature is not a method, and a temperature rise is not a "
    "discharge rate. Examples in the column's meaning are only examples: other answers of the same kind also fit."
)


class FitCheck(BaseModel):
    value_is: str
    fits: bool


def check_fit(llm: LLMProvider, column: Column, value: str, unit: str | None, quote: str) -> str | None:
    """None if the value fits the column, else the reason it doesn't."""
    shown = value if not unit or unit in value else f"{value} {unit}"
    # The value comes last: for the next value of the same quote, Ollama then reuses all it has read before it.
    prompt = (f"Column: {column.name}\nMeaning: {column.description}\n"
              + (f"Expected unit: {column.unit} or an equivalent unit\n" if column.unit else "")
              + f"\nQuote: {quote}\nValue: {shown}\n\nReturn the JSON object.")
    try:
        result = generate_json(llm, prompt, FitCheck, system=SYSTEM)
    except StructuredOutputError:
        return "could not check that the value fits the column"
    return None if result.fits else f"may not answer the column: {' '.join(result.value_is.split())[:80]}"
