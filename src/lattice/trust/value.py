"""Find the value as it is printed in the quote, and check the unit printed next to it. No AI involved."""

import re

from pydantic import BaseModel

from lattice.ingest.normalise import normalise
from lattice.trust.units import KIND_OF, Amount, canonical, convert

NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
AFTER_NUMBER = re.compile(r"\s*(°\s?[A-Za-z]|(?:\^\([^)\s]*\)|[^\s,;:()\[\]-])*)")
TEMPERATURE_WORDS = re.compile(r"temperature|ambient|heated|cooled|warm|\bhot|\bcold", re.I)
RATE_WORDS = re.compile(r"rate|charg|current", re.I)


class Printed(BaseModel):
    text: str                          # exactly as the paper prints it
    unit: str | None = None            # the unit printed after it
    problem: str | None = None         # why its unit can't be right for the column
    amount: Amount | None = None       # the value in the column's unit


def _pattern(value: str) -> re.Pattern | None:
    """Matches `value` whatever its spacing, capitals or thousands commas ("1800" finds "1,800")."""
    chars = [c for c in re.sub(r"(?<=\d),(?=\d{3})", "", normalise(value)[0]) if not c.isspace()]
    if not chars:
        return None
    pattern = re.escape(chars[0])
    for a, b in zip(chars, chars[1:]):
        pattern += (",?" if a.isdigit() and b.isdigit() else r"\s*") + re.escape(b)
    before = r"(?<!\d)(?<!\d[.,])" if chars[0].isdigit() else r"(?<![^\W\d_])" if chars[0].isalpha() else ""
    after = r"(?!\d)(?![.,]\d)" if chars[-1].isdigit() else r"(?![^\W\d_])" if chars[-1].isalpha() else ""
    return re.compile(before + pattern + after, re.IGNORECASE)


def _kind_of_bare_c(text: str, number: re.Match) -> str:
    """ "45 C" is a temperature if the PDF lost the degree sign, "2C" a discharge rate. Unsure: "unclear"."""
    near = text[max(0, number.start() - 50):number.end() + 25]
    rate = RATE_WORDS.search(near)
    if "°C" in text:
        return "discharge rate"                                # this paper does print degree signs
    if float(number[0].replace(",", "")) >= 15:                # few cells are run this fast
        return "unclear" if rate else "temperature"
    spaced = text[number.end():number.end() + 1].isspace()
    return "unclear" if spaced and TEMPERATURE_WORDS.search(near) and not rate else "discharge rate"


def _column_unit(expected: str | None, about: str) -> str | None:
    """The unit to convert to, if the column has just one."""
    if not expected or re.search(r"\s+or\s+|,", expected):
        return None
    return "°C" if expected.strip() == "C" and "temperature" in about.lower() else expected


def _unit_problem(printed: list[tuple[str, str]], expected: str | None, about: str) -> str | None:
    """`printed` holds (unit, kind) for each number in the value whose unit we know."""
    wanted = set()
    for unit in re.split(r"\s+or\s+|,\s*", expected or ""):
        kind = KIND_OF.get(canonical(unit))
        if unit.strip() == "C" and "temperature" in about.lower():
            kind = "temperature"
        if kind is None:
            return None                                        # no unit, or one we don't know: can't judge
        wanted.add(kind)
    if not printed or any(kind in wanted for _, kind in printed):
        return None
    unit, kind = printed[0]
    if kind == "unclear":
        return "unclear whether C is a discharge rate or a temperature that lost its degree sign"
    return f"{unit} is a unit of {kind}, but the column needs {expected}"


def numbers_with_unit(quote: str, expected: str | None, about: str = "") -> list[str]:
    """Every number in the quote printed with a unit of the kind the column needs, such as ["88.8", "9.3"]."""
    text, found = normalise(quote)[0], []
    for number in NUMBER.finditer(text):
        shown = AFTER_NUMBER.match(text, number.end())[1].replace(" ", "").rstrip(".")
        kind = _kind_of_bare_c(text, number) if shown == "C" else KIND_OF.get(canonical(shown))
        if kind and _unit_problem([(shown, kind)], expected, about) is None \
                and _unit_problem([("", "")], expected, about):            # the column's own unit is one we know
            found.append(number[0])
    return list(dict.fromkeys(found))


def find_value(value: str, quote: str, *, unit: str | None = None, expected: str | None = None,
               about: str = "") -> Printed | None:
    """The value as printed in `quote`, or None if it isn't there word for word.

    `unit` is the AI's claim, kept only if it is printed too. `expected` is the column's unit.
    """
    pattern = _pattern(value)
    text = normalise(quote)[0]
    first = None
    for match in pattern.finditer(text) if pattern else ():
        printed, has_number = [], False
        for number in NUMBER.finditer(text, match.start(), match.end()):
            has_number = True
            shown = AFTER_NUMBER.match(text, number.end())[1].replace(" ", "").rstrip(".")
            kind = _kind_of_bare_c(text, number) if shown == "C" else KIND_OF.get(canonical(shown))
            if kind:
                printed.append((shown, kind))
        claimed = _pattern(unit).search(text) if unit and unit.strip() else None
        found = Printed(text=match[0],
                        unit=printed[-1][0] if printed else claimed[0] if claimed and has_number else None,
                        problem=_unit_problem(printed, expected, about))
        if found.problem is None:
            target = _column_unit(expected, about)
            if printed and target:
                unit = "°C" if printed[-1] == ("C", "temperature") else printed[-1][0]
                found.amount = convert(text, match.start(), match.end(), unit, target, about)
            return found
        first = first or found
    return first
