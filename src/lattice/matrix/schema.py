"""Matrix columns. Each column becomes a retrieval query and an extraction instruction."""

from typing import Literal

from pydantic import BaseModel, field_validator

NO_GROUP = "None of these"


def clean_groups(names: list[str]) -> list[str]:
    """Tidy names a person or the LLM wrote: no blanks, repeats or catch-all, and no comma (it separates names)."""
    found = {}
    for name in names:
        name = " ".join(name.replace(",", " ").split())
        if name and name.casefold() not in {"other", "others", NO_GROUP.casefold()}:
            found.setdefault(name.casefold(), name)
    return list(found.values())


class Column(BaseModel):
    name: str
    description: str                     # used as the per-cell search query and in the prompt
    kind: Literal["quantity", "category", "text"]
    unit: str | None = None              # canonical unit for quantities
    groups: list[str] = []               # standard names its values are sorted into (see matrix/group.py)

    _tidy = field_validator("groups")(clean_groups)


BATTERY_COLUMNS = [
    Column(name="Chemistry", kind="category",
           description="battery cell chemistry or cathode material, such as LFP, NMC, NCA or LTO",
           groups=["LFP", "NMC", "NCA", "LCO", "LMO", "LTO"]),
    Column(name="Cooling method", kind="category",
           description="how the battery cell or pack is cooled, such as air cooling, liquid cold plate, "
                       "immersion cooling, phase change material or heat pipe",
           groups=["Natural convection", "Forced air", "Liquid cold plate", "Immersion", "Phase change material",
                   "Heat pipe", "Thermoelectric"]),
    Column(name="Test temperature", kind="quantity", unit="°C",
           description="ambient or test temperature at which the cells or pack were tested"),
    Column(name="Cycle life to 80% SOH", kind="quantity", unit="cycles",
           description="number of charge-discharge cycles until capacity fell to 80% state of health"),
]

COLUMN_SETS = {"battery": BATTERY_COLUMNS}
