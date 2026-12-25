"""Sort a table's values into the column's groups: "forced-air cooling" and "blown air" both into "Forced air".

A group is a label, not something the paper says, so it is always kept apart from the paper's own words. Code sorts
the values that match a name; the LLM sorts the rest, and can only pick a name from the list or none.
"""

import re
from typing import Literal

from pydantic import BaseModel, create_model

from lattice.errors import StructuredOutputError
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.extract import same_value_key
from lattice.matrix.schema import NO_GROUP, Column, clean_groups

MAX_SUGGESTED = 7
MAX_NAME_WORDS = 5
MAX_VALUES = 40                        # values shown to the LLM when it suggests names

PICK_SYSTEM = (
    "You sort one value from a scientific paper into a group. First say in a few words what the value is, using the "
    "quote only to understand it (value_is). Then pick the group that the value itself is a kind of, or another name "
    f"for. If it is only related to a group, belongs to several, or you are not sure, pick '{NO_GROUP}'."
)
SUGGEST_SYSTEM = (
    "You name the groups that the values of one table column are sorted into, so that papers using different words "
    f"for the same thing can be counted together. Give 2 to {MAX_SUGGESTED} names of 1 to 3 words, as commonly used "
    "in the field. Each group must be a different kind of answer to the column, and no two may overlap. "
    "If values are given, every value should fit a group. Do not add a group such as 'other'."
)


class Pick(BaseModel):
    group: str | None                  # None: fits no group
    by: Literal["code", "ai"]


class Names(BaseModel):
    groups: list[str]


def pick_group(llm: LLMProvider, column: Column, value: str, quote: str) -> Pick | None:
    """The value's group, or None if the LLM gave no usable reply."""
    if name := match_group(column, value):
        return Pick(group=name, by="code")
    choice = create_model("GroupPick", value_is=(str, ...), group=(Literal[(*column.groups, NO_GROUP)], ...))
    # The value comes last: for the next value of the same quote, Ollama then reuses all it has read before it.
    prompt = (f"Column: {column.name}\nMeaning: {column.description}\nGroups: {'; '.join(column.groups)}\n"
              f"\nQuote: {quote}\nValue: {value}\n\nReturn the JSON object.")
    try:
        picked = generate_json(llm, prompt, choice, system=PICK_SYSTEM, retries=1).group
    except StructuredOutputError:
        return None
    return Pick(group=None if picked == NO_GROUP else picked, by="ai")


def match_group(column: Column, value: str) -> str | None:
    """The one group whose name is the value in other spelling: hyphens, plural, "PCM" for "phase change material"."""
    matches = [g for g in column.groups if _spellings(g, column.name) & _spellings(value, column.name)]
    return matches[0] if len(matches) == 1 else None


def _spellings(text: str, column: str) -> set[str]:
    """"phase change material (PCM) cooling" gives "phasechangematerial" and "pcm"."""
    inside = re.findall(r"\(([^()]+)\)", text)
    found = set()
    for part in (re.sub(r"\([^()]*\)", " ", text), *inside):
        key = same_value_key(part, column).removesuffix("s")
        words = [w for w in re.findall(r"\w+", part.casefold()) if w not in column.casefold().split()]
        found |= {key, "".join(w[0] for w in words) if len(words) > 2 else ""}
    return found - {""}


def suggest_groups(llm: LLMProvider, column: Column, values: list[str]) -> list[str]:
    """Names for the column, keeping the ones it has. `values` are those already found in the papers."""
    prompt = f"Column: {column.name}\nMeaning: {column.description}\n"
    if values:
        prompt += "Values found in the papers:\n" + "\n".join(f"- {v}" for v in list(dict.fromkeys(values))[:MAX_VALUES]) + "\n"
    if column.groups:
        prompt += f"Groups the user already has (do not repeat them): {'; '.join(column.groups)}\n"
    new = generate_json(llm, f"{prompt}\nReturn the JSON object.", Names, system=SUGGEST_SYSTEM).groups
    new = [n for n in new if len(n.split()) <= MAX_NAME_WORDS][:MAX_SUGGESTED]
    return clean_groups([*column.groups, *new])
