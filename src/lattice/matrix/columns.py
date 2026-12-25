"""Column sets made by the user: suggested by the LLM from a question, then edited by hand, saved as JSON."""

import re
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from lattice.errors import LatticeError
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.matrix.schema import COLUMN_SETS, Column

MAX_SUGGESTED = 6
MAX_TITLES = 30
NO_UNIT = {"", "-", "none", "null", "n/a", "na", "text", "unitless", "dimensionless"}
WISH = re.compile(r"(?P<name>[^\[\]:]+?)\s*(?:\[(?P<unit>[^\]]*)\])?\s*(?::\s*(?P<description>.+))?")
COLUMNS = TypeAdapter(list[Column])

SYSTEM = (
    "You design the columns of a table that compares scientific papers, one row per paper. "
    f"Suggest 3 to {MAX_SUGGESTED} columns that together answer the user's question. Each column is one fact that "
    "a single sentence of a paper can state, such as a material, a method, a condition or a measured result. "
    "Do not suggest title, authors, year or journal. "
    "name: at most 5 words, without the unit. description: what to look for, in the words papers use, "
    "and for anything that is not a number, 'such as' with 3 or 4 example answers. unit: the usual unit for a measured number, or null for anything else."
)


class SuggestedColumn(BaseModel):
    name: str
    description: str
    unit: str | None = None


class Suggestion(BaseModel):
    columns: list[SuggestedColumn]


def make_column(name: str, description: str | None = None, unit: str | None = None) -> Column:
    unit = (unit or "").strip()
    unit = None if unit.lower() in NO_UNIT else unit
    name = " ".join(name.split())
    return Column(name=name, description=(description or "").strip() or name,
                  kind="quantity" if unit else "text", unit=unit)


def parse_wish(text: str) -> Column:
    """A column typed by the user: "Name", "Name [unit]" or "Name [unit]: what to look for"."""
    match = WISH.fullmatch(text.strip())
    if not match:
        raise LatticeError(f'Can\'t read the column {text!r}. Write it as "Name [unit]: what to look for" '
                           "(unit and description are optional).")
    return make_column(match["name"], match["description"], match["unit"])


def merge(columns: list[Column], new: list[Column]) -> list[Column]:
    """Add `new` to `columns`; one with the same name (ignoring case) replaces the old one."""
    merged = {c.name.casefold(): c for c in columns}
    merged.update({c.name.casefold(): c for c in new})
    return list(merged.values())


def remove(columns: list[Column], names: list[str]) -> list[Column]:
    unwanted = {" ".join(n.split()).casefold() for n in names}
    unknown = unwanted - {c.name.casefold() for c in columns}
    if unknown:
        raise LatticeError(f"No such column: {', '.join(sorted(unknown))}. "
                           f"Columns: {', '.join(c.name for c in columns) or 'none'}")
    return [c for c in columns if c.name.casefold() not in unwanted]


def suggest_columns(llm: LLMProvider, question: str, titles: list[str]) -> list[Column]:
    prompt = f"Question: {question}"
    if titles:
        prompt += "\n\nPapers in the table:\n" + "\n".join(f"- {t}" for t in titles[:MAX_TITLES])
    found = generate_json(llm, prompt, Suggestion, system=SYSTEM).columns
    columns = merge([], [make_column(c.name, c.description, c.unit) for c in found if c.name.strip()])
    return columns[:MAX_SUGGESTED]


def _path(folder: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise LatticeError(f"Bad column set name {name!r}: use only letters, digits, - and _")
    return folder / f"{name}.json"


def set_names(folder: Path) -> list[str]:
    return [*COLUMN_SETS, *sorted(p.stem for p in folder.glob("*.json") if p.stem not in COLUMN_SETS)]


def load_columns(folder: Path, name: str) -> list[Column]:
    if name in COLUMN_SETS:
        return COLUMN_SETS[name]
    path = _path(folder, name)
    if not path.is_file():
        raise LatticeError(f"Unknown column set {name!r}. Known: {', '.join(set_names(folder))}")
    try:
        return COLUMNS.validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise LatticeError(f"{path} is not a valid column set: {str(error).splitlines()[0]}") from error


def save_columns(folder: Path, name: str, columns: list[Column]) -> Path:
    if name in COLUMN_SETS:
        raise LatticeError(f"{name!r} is built in and can't be changed. Choose another --name.")
    if not columns:
        raise LatticeError("A column set needs at least one column.")
    path = _path(folder, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(COLUMNS.dump_json(columns, indent=2).decode(), encoding="utf-8")
    return path
