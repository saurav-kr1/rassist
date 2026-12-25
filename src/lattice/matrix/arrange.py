"""Which group each value of the table belongs to, such as which cooling method "10 °C" was measured with. No LLM.

This lets the page show one row per group instead of one row per paper. A value is put under a group only if its own
sentence names just that group, or if the paper has no other one. Otherwise it is unclear, and the user can choose.
"""

import re

from lattice.errors import LatticeError
from lattice.matrix.count import groups_of
from lattice.matrix.schema import NO_GROUP

# "20 °C lower than liquid cooling" is about something else than liquid cooling. "more than 5 °C" compares nothing.
AGAINST = re.compile(r"\bcompar|\bversus\b|\bvs\b|\brelative to\b|\brespect to\b|\bwithout\b|\binstead of\b|\bunlike\b|"
                     r"\bthan\b(?!\s+(?:about |approximately |around )?[~≈-]?\s*\d)", re.I)


def arrange(table: dict, by: int) -> dict[str, dict]:
    """Place of a value ("paper-column-value") -> its group in column `by` or None, `how` it was found, and `why` not.

    `how` is "you" (the user chose), "named" (in the sentence) or "only" (the paper has no other group).
    """
    if not (0 <= by < len(table["columns"]) and table["columns"][by]["groups"]):
        raise LatticeError("Choose a column that has groups.")
    name, groups = table["columns"][by]["name"], table["columns"][by]["groups"]
    places = {}
    for i, paper in enumerate(table["papers"]):
        names = _wordings(table, i, by)
        for k, cell in enumerate(paper["cells"]):
            for n, value in enumerate(cell["values"] if k != by else []):
                chosen = value.get("belongs", {})
                if name in chosen and chosen[name] in (None, *groups):
                    group, how, why = chosen[name], "you", "" if chosen[name] else "you marked it as not clear"
                else:
                    group, how, why = _find_group(value, names, paper, i, by)
                places[f"{i}-{k}-{n}"] = {"group": group, "how": how, "why": why}
    return places


def _find_group(value: dict, names: dict[str, set[str]], paper: dict, i: int, k: int) -> tuple[str | None, str, str]:
    quote = " ".join(s["quote"] for s in value["sources"])
    named = _named(quote, names)
    if len(named) > 1:
        return None, "", "the sentence names several"
    if named and AGAINST.search(quote):
        return None, "", "the sentence makes a comparison"
    if named == {NO_GROUP}:
        return None, "", "the sentence names one that is in none of the groups"
    if named:
        return named.pop(), "named", ""
    if value["cites"]:                                         # the paper's own group says nothing about other work
        return None, "", "the sentence names none, and cites other work"
    own = [g for g, values in groups_of(paper, i, k).items() if any(not cites for _, cites in values)]
    unsorted = k >= len(paper["cells"]) or any(not v["group_by"] for v in paper["cells"][k]["values"])
    if own == [NO_GROUP] or not own:
        return None, "", "the sentence names none, and none was found in the paper"
    if len(own) > 1 or unsorted:
        return None, "", "the sentence names none, and the paper has several"
    return own[0], "only", ""


def _wordings(table: dict, i: int, k: int) -> dict[str, set[str]]:
    """pattern -> the groups it means: the groups' names and the papers' own words, those of paper `i` first."""
    column, found = table["columns"][k], {}
    for paper in [table["papers"][i], *table["papers"]]:
        known = set(found)
        for value in paper["cells"][k]["values"] if k < len(paper["cells"]) else []:
            if value["group_by"]:
                for pattern in _patterns(value["value"], column["name"]) - known:
                    found.setdefault(pattern, set()).add(value["group"] or NO_GROUP)
    for name in column["groups"]:
        for pattern in _patterns(name, column["name"]) - set(found):
            found[pattern] = {name}
    return found


def _patterns(text: str, column: str) -> set[str]:
    """How `text` may be printed: "phase-change material (PCM) cooling" also as "phase change materials" and "PCM"."""
    found = set()
    for part in (re.sub(r"\([^()]*\)", " ", text), *re.findall(r"\(([^()]+)\)", text)):
        words = re.findall(r"[^\W_]+", part)
        short = [w for w in words if w.casefold() not in column.casefold().split()]
        # Not just "air" for "air cooling": it is too common a word.
        for form in (words, short if len(short) > 1 or short and short[0].isupper() else []):
            if form:
                found.add(r"[\W_]*".join(w.casefold() for w in form).removesuffix("s"))
        if len(short) > 2:
            found.add("".join(w[0].casefold() for w in short))
    return found


def _named(quote: str, names: dict[str, set[str]]) -> set[str]:
    """The groups named in the quote. The longest wording wins: "natural air cooling" is not also "air cooling"."""
    rest, named = quote.casefold(), set()
    for pattern in sorted(names, key=lambda p: len(p.replace(r"[\W_]*", "")), reverse=True):
        rest, hits = re.subn(rf"(?<![^\W_]){pattern}s?(?![^\W_])", " | ", rest)
        if hits:
            named |= names[pattern]
    return named
