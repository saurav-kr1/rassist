"""Units: which kind each one measures, and exact conversion to the column's unit. No AI involved."""

import re
from fractions import Fraction

from pydantic import BaseModel

from lattice.ingest.normalise import normalise

# (kind, unit -> size in the family's base unit). Only units of one family convert into each other; None: never convert.
# Units are case-sensitive: mW and MW, or s and S, are different things.
FAMILIES: list[tuple[str, dict[str, str | None]]] = [
    ("temperature", {"°C": None, "℃": None, "°F": None, "K": None}),                 # see _temperature
    ("discharge rate", {"C": None}),
    ("percentage", {"%": None}),
    ("number of cycles", {"cycles": None, "cycle": None}),
    ("time", {"ms": "1e-3", **dict.fromkeys(("s", "sec", "second", "seconds"), "1"),
              **dict.fromkeys(("min", "minute", "minutes"), "60"), **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), "3600"),
              **dict.fromkeys(("day", "days"), "86400"), **dict.fromkeys(("month", "months", "year", "years"))}),
    ("voltage", {"mV": "1e-3", "V": "1", "volt": "1", "volts": "1", "kV": "1e3"}),
    ("current", {"mA": "1e-3", "A": "1", "ampere": "1", "amperes": "1", "kA": "1e3"}),
    ("charge", {"mAh": "1e-3", "Ah": "1"}),
    ("energy", {"Wh": "3600", "kWh": "3.6e6", "MWh": "3.6e9", "J": "1", "kJ": "1e3", "MJ": "1e6"}),
    ("power", {"mW": "1e-3", "W": "1", "kW": "1e3", "MW": "1e6"}),
    ("length", {"nm": "1e-9", "µm": "1e-6", "μm": "1e-6", "mm": "1e-3", "cm": "1e-2", "m": "1", "km": "1e3"}),
    ("mass", {"mg": "1e-3", "g": "1", "kg": "1e3"}),
    ("flow rate", {**dict.fromkeys(("mL/min", "ml/min"), "1"), **dict.fromkeys(("L/min", "l/min"), "1e3"),
                   "L/h": "1000/60", "L/s": "6e4"}),
    ("flow rate", {"kg/s": "1e3", "g/s": "1"}),
    ("speed", {"mm/s": "1e-3", "cm/s": "1e-2", "m/s": "1"}),
    ("pressure", {"Pa": "1", "kPa": "1e3", "MPa": "1e6", "bar": "1e5", "mbar": "100"}),
    ("energy per mass", {"Wh/kg": "3600", "kJ/kg": "1e3", "J/g": "1e3", "J/kg": "1"}),
    ("energy per volume", {"Wh/L": None}),
    ("specific heat", {"J/kgK": "1", "kJ/kgK": "1e3", "J/gK": "1e3", "Jkg-1K-1": "1"}),
    ("heat conductivity", {"W/mK": "1", "Wm-1K-1": "1"}),
    ("heat transfer coefficient", {"W/m2K": "1", "Wm-2K-1": "1"}),
    ("heat flux", {"W/m2": "1", "kW/m2": "1e3"}),
    ("area", {"mm2": "1e-6", "cm2": "1e-4", "m2": "1"}),
    ("volume", {"mm3": "1e-3", "cm3": "1", "mL": "1", "ml": "1", "L": "1e3", "m3": "1e6"}),
    ("density", {"kg/m3": "1", "kgm-3": "1", "g/cm3": "1e3"}),
]


def canonical(unit: str) -> str:
    """One spelling per unit: "W/(m²·K)", "W/m^(2)K" and "W/m2 K" are all "W/m2K"."""
    return re.sub(r"[\s^()·⋅*]", "", normalise(unit)[0])


def _size(text: str | None) -> Fraction | None:
    top, _, bottom = (text or "").partition("/")
    return Fraction(top) / Fraction(bottom or 1) if top else None


KIND_OF = {canonical(unit): kind for kind, units in FAMILIES for unit in units}
SIZE_OF = {canonical(unit): (n, _size(size)) for n, (_, units) in enumerate(FAMILIES) for unit, size in units.items()}

DIFFERENCE = re.compile(r"differen|reduc|\brise|rising|drop|decreas|increas|gradient|uniformity|lower|higher|cooler|"
                        r"warmer|hotter|delta|\bby\b|Δ", re.I)
RANGE = re.compile(r"\s*[^\d\s-]{0,4}\s*(?:-|to|and)\s*")          # between the numbers of "5-8 °C" and "5 °C to 8 °C"
NOT_THE_WHOLE_UNIT = re.compile(r"\s*(?:/|per\b|°|K\b|[^\W\d]+\^?\(?-\d)")     # "150 Wh kg-1", "5 °C/min", "1.2 J/g °C"


class Amount(BaseModel):
    """A value in the column's unit."""
    text: str                          # "49.85", or "5 to 8"
    unit: str
    same: bool                         # the paper already uses this unit
    exact: bool                        # else rounded

    @property
    def shown(self) -> str:
        return f"{'=' if self.exact else '≈'} {self.text} {self.unit}"


def convert(quote: str, start: int, end: int, unit: str, target: str, about: str) -> Amount | None:
    """The value at quote[start:end], printed with `unit`, in `target`. None if that can't be done for sure.

    `about` is the column's name and description.
    """
    spans = [m.span() for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", quote[start:end])]
    if not spans or len(spans) > 2 or len(spans) == 2 and not RANGE.fullmatch(quote[start:end], spans[0][1], spans[1][0]):
        return None
    number_end = start + spans[-1][1]
    unit_at = re.match(r"\s*", quote[number_end:]).end() + number_end
    if NOT_THE_WHOLE_UNIT.match(quote, unit_at + _printed_length(quote[unit_at:], unit)):
        return None
    numbers = []
    for a, b in spans:
        before = quote[:start + a]
        minus = before.endswith("-") and not re.search(r"(?:[^\s(\[=:]|(?:\d|%|°C)\s+)-$", before)      # not a range
        if minus and a == 0:
            return None                                        # the value as listed has lost its minus
        numbers.append((-1 if minus else 1) * Fraction(quote[start + a:start + b].replace(",", "")))
    source, wanted = canonical(unit), canonical(target)
    (family, size), (other, wanted_size) = SIZE_OF.get(source, (-1, None)), SIZE_OF.get(wanted, (-2, None))
    same = source == wanted or family == other and size is not None and size == wanted_size
    if same:
        results = numbers
    elif KIND_OF.get(source) == KIND_OF.get(wanted) == "temperature":
        before = re.split(r"[,.;]\s", quote[max(0, start - 40):start])[-1]           # only its own part of the sentence
        after = re.split(r"[,.;](?:\s|$)", quote[number_end:number_end + 25])[0]
        results = _temperature(numbers, source, wanted, about, before, after)
    else:
        results = [n * size / wanted_size for n in numbers] if family == other and size and wanted_size else None
    if results is None or any(n and abs(n) < Fraction("1e-6") for n in results):        # too small to write out
        return None
    digits = max(5, *(sum(c.isdigit() for c in quote[start + a:start + b]) + 1 for a, b in spans))       # more than the paper gives
    written = [_write(r, digits) for r in results]
    return Amount(text=" to ".join(text for text, _ in written), unit=" ".join(target.split()), same=same,
                  exact=all(exact for _, exact in written))


def _temperature(numbers: list[Fraction], source: str, wanted: str, about: str, before: str,
                 after: str) -> list[Fraction] | None:
    """323 K is 49.85 °C, but a difference of 5 K is one of 5 °C. None if it is unclear which one this is."""
    in_column, in_quote = bool(DIFFERENCE.search(about)), bool(DIFFERENCE.search(f"{before} {after}"))
    if source == "K":                                          # the number itself tells: no battery is tested at 5 K
        if all(n >= 200 for n in numbers) and not in_column:
            difference = False
        elif all(n < 100 for n in numbers) and (in_column or in_quote):
            difference = True
        else:
            return None
    elif in_column != in_quote or in_column and re.search(r"\b(?:from|to|at)\s*-?$", before):     # "fell from 104 °F"
        return None
    else:
        difference = in_column
    step = {"°C": Fraction(1), "K": Fraction(1), "°F": Fraction(5, 9)}
    zero = {"°C": Fraction(0), "K": Fraction("-273.15"), "°F": Fraction(-160, 9)}      # 0 of each scale, in °C
    if difference:
        return [n * step[source] / step[wanted] for n in numbers]
    return [(n * step[source] + zero[source] - zero[wanted]) / step[wanted] for n in numbers]


def _printed_length(text: str, unit: str) -> int:
    """How much of `text` is the unit; `unit` has no spaces, `text` may ("° C")."""
    at = 0
    for c in unit:
        while at < len(text) and text[at] == " " != c:
            at += 1
        if at >= len(text) or text[at] != c:
            return 0
        at += 1
    return at


def _write(number: Fraction, digits: int) -> tuple[str, bool]:
    """The number with at most `digits` digits that count, and whether that is exact. Never "1e+06"."""
    rounded = Fraction(f"{float(number):.{digits - 1}e}")
    text = f"{float(rounded):.12f}".rstrip("0").rstrip(".")
    return text, Fraction(text) == number
