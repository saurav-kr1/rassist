"""Count the papers in each group of a filled table, or in each pair of groups from two columns. No LLM.

A paper is counted once per group, however many of its values are in it. A value from a sentence that cites another
paper shows what others did, so a paper with only such values is listed apart and not counted.
"""

from lattice.errors import LatticeError
from lattice.matrix.schema import NO_GROUP


def count_papers(table: dict, rows: int, across: int | None = None) -> dict:
    """`table` is the page's table; `rows` and `across` are positions of columns that have groups.

    Each cell holds {"counted": [...], "cited": [...]}, lists of {"paper": position, "values": ["paper-column-value"]}.
    `left_out` says which papers could not be placed, and why: they may still belong to a group with none found.
    """
    chosen = [rows] if across is None else [rows, across]
    if len(set(chosen)) < len(chosen) or not all(
            0 <= k < len(table["columns"]) and table["columns"][k]["groups"] for k in chosen):
        raise LatticeError("Choose columns that have groups.")
    placed, left_out = [], []
    for i, paper in enumerate(table["papers"]):
        found = [_groups_of(paper, i, k) for k in chosen]
        missing = [(k, _why_missing(paper, k)) for k, groups in zip(chosen, found) if not groups]
        placed.append(found)
        left_out += [{"paper": i, "column": k, "why": why} for k, why in missing]

    def names(at: int) -> list[str]:
        extra = [NO_GROUP] if any(NO_GROUP in found[at] for found in placed) else []
        return [*table["columns"][chosen[at]]["groups"], *extra]

    def cell(*groups: str) -> dict:
        result = {"counted": [], "cited": []}
        for i, found in enumerate(placed):
            values = [column.get(group) for column, group in zip(found, groups)]
            if all(values):
                own = all(any(not cites for _, cites in v) for v in values)
                result["counted" if own else "cited"].append({"paper": i, "values": [key for v in values for key, _ in v]})
        return result

    names_across = names(1) if across is not None else []
    return {"rows": names(0), "across": names_across, "left_out": left_out,
            "cells": [[cell(row, name) for name in names_across] if names_across else [cell(row)] for row in names(0)]}


def _groups_of(paper: dict, i: int, k: int) -> dict[str, list[tuple[str, bool]]]:
    """group -> [(place of the value in the table, whether it may be from other work)]"""
    found: dict[str, list[tuple[str, bool]]] = {}
    for n, value in enumerate(paper["cells"][k]["values"] if k < len(paper["cells"]) else []):
        if value["group_by"]:                                 # else not sorted yet
            found.setdefault(value["group"] or NO_GROUP, []).append((f"{i}-{k}-{n}", value["cites"]))
    return found


def _why_missing(paper: dict, k: int) -> str:
    if k >= len(paper["cells"]):
        return "not filled"
    cell = paper["cells"][k]
    return "not sorted" if cell["values"] else {"not_reported": "not found", "unverified": "not confirmed"}.get(cell["status"], "failed")
