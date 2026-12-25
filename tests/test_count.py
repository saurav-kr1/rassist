import pytest

from lattice.errors import LatticeError
from lattice.matrix.count import count_papers


def value(group, by="ai", cites=False):
    return {"value": "x", "group": group, "group_by": by, "cites": cites}


def cell(*values, status="quote_verified"):
    return {"status": status, "values": list(values)}


TABLE = {
    "columns": [{"name": "Cooling", "groups": ["Air", "PCM", "Spray"]}, {"name": "Cell", "groups": ["LFP", "NMC"]},
                {"name": "Heat", "groups": []}],
    "papers": [
        {"cells": [cell(value("Air"), value("Air"), value("PCM")), cell(value("LFP")), cell()]},
        {"cells": [cell(value("Air", cites=True)), cell(value("NMC")), cell()]},
        {"cells": [cell(value(None)), cell(status="not_reported"), cell()]},
        {"cells": [cell(value(None, by=None))]},              # not sorted, and the second column not filled yet
    ]}


def numbers(result):
    return [[(len(c["counted"]), len(c["cited"])) for c in row] for row in result["cells"]]


def test_each_paper_counts_once_and_cited_work_apart():
    result = count_papers(TABLE, 0)
    assert result["rows"] == ["Air", "PCM", "Spray", "None of these"]
    assert numbers(result) == [[(1, 1)], [(1, 0)], [(0, 0)], [(1, 0)]]
    assert result["cells"][0][0]["counted"] == [{"paper": 0, "values": ["0-0-0", "0-0-1"]}]
    assert result["left_out"] == [{"paper": 3, "column": 0, "why": "not sorted"}]


def test_two_columns():
    result = count_papers(TABLE, 0, 1)
    assert result["across"] == ["LFP", "NMC"]
    assert numbers(result) == [[(1, 0), (0, 1)], [(1, 0), (0, 0)], [(0, 0), (0, 0)], [(0, 0), (0, 0)]]
    assert [(p["paper"], p["why"]) for p in result["left_out"]] == [(2, "not found"), (3, "not sorted"), (3, "not filled")]


@pytest.mark.parametrize("rows, across", [(2, None), (0, 0), (9, None), (-1, None)])
def test_only_columns_with_groups(rows, across):
    with pytest.raises(LatticeError):
        count_papers(TABLE, rows, across)
