"""Matrix columns. Each column becomes a retrieval query and an extraction instruction."""

from typing import Literal

from pydantic import BaseModel


class Column(BaseModel):
    name: str
    description: str                     # used as the per-cell search query and in the prompt
    kind: Literal["quantity", "category", "text"]
    unit: str | None = None              # canonical unit for quantities
    allowed: list[str] = []              # typical answers for categories (hints, not labels)


BATTERY_COLUMNS = [
    Column(name="Chemistry", kind="category",
           description="battery cell chemistry or cathode material, such as LFP, NMC, NCA or LTO",
           allowed=["LFP", "NMC", "NCA", "LCO", "LMO", "LTO", "other"]),
    Column(name="Cooling method", kind="category",
           description="how the battery cell or pack is cooled, such as air cooling, liquid cold plate, "
                       "immersion cooling, phase change material or heat pipe",
           allowed=["air", "liquid cold plate", "immersion", "phase change material", "heat pipe",
                    "hybrid", "other"]),
    Column(name="Test temperature", kind="quantity", unit="°C",
           description="ambient or test temperature at which the cells or pack were tested"),
    Column(name="Cycle life to 80% SOH", kind="quantity", unit="cycles",
           description="number of charge-discharge cycles until capacity fell to 80% state of health"),
]

COLUMN_SETS = {"battery": BATTERY_COLUMNS}
