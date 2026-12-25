"""Find the value as it is printed in the quote, and check the unit printed next to it. No AI involved."""

import re

from pydantic import BaseModel

from lattice.ingest.normalise import normalise

KINDS = {                      # units are case-sensitive: mW and MW, or s and S, are different things
    "temperature": "°C ℃ °F K",
    "discharge rate": "C",
    "percentage": "%",
    "number of cycles": "cycles cycle",
    "time": "ms s sec second seconds min minute minutes h hr hrs hour hours day days month months year years",
    "voltage": "mV V kV", "current": "mA A kA", "charge": "mAh Ah", "energy": "Wh kWh MWh J kJ MJ",
    "power": "mW W kW MW", "length": "nm µm μm mm cm m km", "mass": "mg g kg",
    "flow rate": "mL/min ml/min L/min l/min L/h L/s kg/s g/s", "speed": "mm/s cm/s m/s",
    "pressure": "Pa kPa MPa bar mbar", "energy per mass": "Wh/kg", "energy per volume": "Wh/L",
    "heat conductivity": "W/mK Wm-1K-1", "heat transfer coefficient": "W/m2K Wm-2K-1", "heat flux": "W/m2 kW/m2",
    "area": "mm2 cm2 m2", "volume": "mm3 cm3 m3 mL ml L", "density": "kg/m3 g/cm3 kgm-3",
}


def _canonical(unit: str) -> str:
    """One spelling per unit: "W/(m²·K)", "W/m^(2)K" and "W/m2 K" are all "W/m2K"."""
    return re.sub(r"[\s^()·⋅*]", "", normalise(unit)[0])


KIND_OF = {_canonical(unit): kind for kind, units in KINDS.items() for unit in units.split()}
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
AFTER_NUMBER = re.compile(r"\s*(°\s?[A-Za-z]|(?:\^\([^)\s]*\)|[^\s,;:()\[\]-])*)")
TEMPERATURE_WORDS = re.compile(r"temperature|ambient|heated|cooled|warm|\bhot|\bcold", re.I)
RATE_WORDS = re.compile(r"rate|charg|current", re.I)


class Printed(BaseModel):
    text: str                          # exactly as the paper prints it
    unit: str | None = None            # the unit printed after it
    problem: str | None = None         # why its unit can't be right for the column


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


def _unit_problem(printed: list[tuple[str, str]], expected: str | None, about: str) -> str | None:
    """`printed` holds (unit, kind) for each number in the value whose unit we know."""
    wanted = set()
    for unit in re.split(r"\s+or\s+|,\s*", expected or ""):
        kind = KIND_OF.get(_canonical(unit))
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
        kind = _kind_of_bare_c(text, number) if shown == "C" else KIND_OF.get(_canonical(shown))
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
            kind = _kind_of_bare_c(text, number) if shown == "C" else KIND_OF.get(_canonical(shown))
            if kind:
                printed.append((shown, kind))
        claimed = _pattern(unit).search(text) if unit and unit.strip() else None
        found = Printed(text=match[0],
                        unit=printed[-1][0] if printed else claimed[0] if claimed and has_number else None,
                        problem=_unit_problem(printed, expected, about))
        if found.problem is None:
            return found
        first = first or found
    return first
