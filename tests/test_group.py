import json

import pytest
from rag_helpers import FakeLLM

from lattice.matrix.group import match_group, pick_group, suggest_groups
from lattice.matrix.schema import Column

COOLING = Column(name="Cooling method", description="how cells are cooled", kind="text",
                 groups=["Natural convection", "Forced air", "Immersion", "PCM", "forced  air", "Other", ""])


def test_names_are_tidied():
    assert COOLING.groups == ["Natural convection", "Forced air", "Immersion", "PCM"]


@pytest.mark.parametrize("value, group", [
    ("forced-air cooling", "Forced air"), ("Immersion cooling", "Immersion"), ("PCM cooling", "PCM"),
    ("phase change materials", "PCM"), ("phase change material (PCM) cooling", "PCM"),
    ("natural convection", "Natural convection"),
    ("air", None), ("PCM and forced air", None), ("spray cooling", None)])     # not the same words: the LLM decides
def test_code_sorts_other_spellings(value, group):
    assert match_group(COOLING, value) == group


def test_llm_picks_only_from_the_list():
    def pick(*groups):
        llm = FakeLLM(*[json.dumps({"value_is": "x", "group": g}) for g in groups])
        return pick_group(llm, COOLING, "blown air", "Air was blown over the cells."), llm

    picked, llm = pick("Forced air")
    assert (picked.group, picked.by) == ("Forced air", "ai")
    assert "Air was blown" in llm.prompts[0]
    assert pick("None of these")[0].group is None
    assert pick("Wind", "Wind")[0] is None                       # never a name that isn't in the list
    assert pick_group(FakeLLM(), COOLING, "PCM", "").by == "code"  # no LLM call


def test_suggested_names_are_added_to_the_users():
    llm = FakeLLM(json.dumps({"groups": ["Spray", "forced air", "other", "a name that is far too long"]}))
    assert suggest_groups(llm, COOLING, ["spray cooling"]) == [*COOLING.groups, "Spray"]
    assert "- spray cooling" in llm.prompts[0]
