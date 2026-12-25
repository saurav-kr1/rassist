import pytest

from lattice.errors import LatticeError
from lattice.matrix.arrange import arrange

COLUMNS = [{"name": "Cooling method", "unit": None, "groups": ["Forced air", "Liquid", "Phase change material"]},
           {"name": "Drop", "unit": "°C", "groups": []}]


def method(value, group, cites=False, by="ai"):
    return {"value": value, "group": group, "group_by": by, "cites": cites}


def number(quote, cites=False, **more):
    return {"value": "5 °C", "cites": cites, "sources": [{"quote": quote, "cites": cites}]} | more


def paper(methods, *numbers):
    return {"cells": [{"status": "", "values": methods}, {"status": "", "values": list(numbers)}]}


def places(*papers):
    return {key: (p["group"], p["how"]) for key, p in arrange({"columns": COLUMNS, "papers": list(papers)}, 0).items()}


BOTH = [method("air cooling", "Forced air"), method("liquid cooling", "Liquid")]
UNCLEAR = (None, "")


def test_a_value_goes_to_the_method_in_its_sentence_or_the_papers_only_one():
    found = places(paper(BOTH, number("Liquid cooling lowered it by 5 °C."), number("Air cooling gave 5 °C.")),
                   paper([method("cold plate", "Liquid")], number("The peak fell by 5 °C.")))
    assert found == {"0-1-0": ("Liquid", "named"), "0-1-1": ("Forced air", "named"), "1-1-0": ("Liquid", "only")}


@pytest.mark.parametrize("quote", [
    "Air cooling and liquid cooling lowered it by 5 °C.",                      # two groups
    "The system was 5 °C lower when compared with only liquid cooling.",       # names what it was compared with
    "It ran 5 °C cooler than liquid cooling.",
    "It fell by 5 °C.",                                                        # none, and the paper has two
    "Forced air and PCM lowered it by 5 °C.",                                  # PCM is known from the group's name
])
def test_unclear(quote):
    table = {"columns": COLUMNS, "papers": [paper(BOTH, number(quote))]}
    [place] = arrange(table, 0).values()
    assert place["group"] is None and place["why"]


@pytest.mark.parametrize("quote, group", [
    ("With forcedair cooling it fell by more than 5 °C.", "Forced air"),       # hyphen lost in the PDF; not a comparison
    ("Phase-change materials lowered it by 5 °C.", "Phase change material"),
    ("The PCM lowered it by 5 °C in ambient air.", "Phase change material"),   # "air" alone is no method
])
def test_named(quote, group):
    assert places(paper(BOTH, number(quote)))["0-1-0"] == (group, "named")


def test_the_longest_name_wins_and_the_papers_own_words_come_first():
    natural = method("natural air cooling", None)
    assert places(paper([*BOTH, natural], number("Natural air cooling lowered it by 5 °C.")))["0-1-0"] == UNCLEAR
    other = paper([method("plate cooling", "Forced air")])
    own = paper([*BOTH, method("plate cooling", "Liquid")], number("Plate cooling gave 5 °C."))
    assert places(other, own)["1-1-0"] == ("Liquid", "named")


def test_other_work():
    cited = method("air cooling", "Forced air", cites=True)
    found = places(paper([method("liquid cooling", "Liquid"), cited], number("It fell by 5 °C."),
                         number("It fell by 5 °C [3].", cites=True), number("Air cooling gave 5 °C [3].", cites=True)))
    assert list(found.values()) == [("Liquid", "only"), UNCLEAR, ("Forced air", "named")]


def test_a_paper_with_unsorted_methods_has_no_only_one():
    assert places(paper([BOTH[0], method("mist", None, by=None)], number("It fell by 5 °C.")))["0-1-0"] == UNCLEAR


def test_the_users_choice_wins_until_its_group_is_gone():
    quote = "Liquid cooling lowered it by 5 °C."
    found = places(paper(BOTH, *(number(quote, belongs={"Cooling method": g}) for g in ("Forced air", None, "Old name"))))
    assert list(found.values()) == [("Forced air", "you"), (None, "you"), ("Liquid", "named")]


@pytest.mark.parametrize("by", [1, 9, -1])
def test_only_columns_with_groups(by):
    with pytest.raises(LatticeError):
        arrange({"columns": COLUMNS, "papers": []}, by)
