import json

import pytest
from pydantic import BaseModel
from rag_helpers import FakeEmbedder, FakeLLM, FakeReranker
from test_store import save

from lattice.answer.answer import answer_question
from lattice.errors import StructuredOutputError
from lattice.llm.structured import extract_json, generate_json
from lattice.matrix.extract import extract_cell, same_value_key
from lattice.matrix.schema import BATTERY_COLUMNS, Column
from lattice.retrieve.hybrid import Retriever
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore
from lattice.trust.quote import check_quote




class Pair(BaseModel):
    a: int
    b: str


def test_generate_json_retries_then_succeeds():
    llm = FakeLLM("not json at all", '```json\n{"a": 1, "b": "x"}\n```')
    assert generate_json(llm, "give pair", Pair) == Pair(a=1, b="x")
    assert "not valid" in llm.prompts[1] and llm.schemas[0]["title"] == "Pair"


def test_generate_json_gives_up():
    with pytest.raises(StructuredOutputError):
        generate_json(FakeLLM("{}", "{}", "{}"), "p", Pair)


def test_extract_json_strips_words_around():
    assert extract_json('Sure! {"a": 1} hope it helps') == '{"a": 1}'


@pytest.fixture
def setup(tmp_path):
    store, emb, vec = Store(tmp_path / "i.db"), FakeEmbedder(), MemoryVectorStore()
    chunks = save(store, "a", ["Immersion cooling kept LFP cells below 40 \u00b0C.",
                               "After testing at 45 \u00b0C the cells reached a cycle life of 1,800 cycles "
                               "to 80% state of health."])
    vec.add("a", [c.chunk_id for c in chunks], emb.embed_passages([c.text for c in chunks]))
    return store, Retriever(store, emb, vec, FakeReranker())


def test_quote_check(setup):
    store, _ = setup
    ok = check_quote(store, "a", "reached a cycle life of 1,800  cycles", value="1800", page=2)
    assert ok.passed and ok.found_page == 2 and "1,800" in ok.raw_quote
    assert check_quote(store, "a", "reached a cycle life of 1,800 cycles", value="1800", page=1).reason \
        == "quote is on page 2, not page 1"
    assert check_quote(store, "a", "reached a cycle life of 2,000 cycles").reason == "quote not found in paper"
    assert check_quote(store, "a", "reached a cycle life of 1,800 cycles", value="2000").reason \
        == "value not in quote"


def listed(*values):
    """The LLM's reply for one passage: (value, unit, condition) each."""
    return json.dumps({"values": [dict(zip(("value", "unit", "condition"), v)) for v in values]})


class CellLLM(FakeLLM):
    """Lists `replies[text]` for the passage holding that text, and says every value fits unless it has `bad` in it."""

    def __init__(self, replies, bad="nothing"):
        super().__init__()
        self.by_text, self.bad = replies, bad

    def generate(self, prompt, **options):
        if "Passage: " in prompt:
            passage = prompt.split("Passage: ")[1]
            reply = next((r for text, r in self.by_text.items() if text in passage), listed())
        else:
            value = prompt.split("Value: ")[1].split("\n")[0]
            reply = json.dumps({"value_is": "something else", "fits": self.bad not in value})
        self.replies = [reply]
        return super().generate(prompt, **options)


def cell_of(tmp_path, pages, column, replies, **options):
    store, emb, vec = Store(tmp_path / "c.db"), FakeEmbedder(), MemoryVectorStore()
    chunks = save(store, "a", pages)
    vec.add("a", [c.chunk_id for c in chunks], emb.embed_passages([c.text for c in chunks]))
    llm = CellLLM(replies, **options)
    return extract_cell(llm, Retriever(store, emb, vec, FakeReranker()), store, "a", column), llm


PEAK = Column(name="Maximum temperature", description="highest battery temperature reached", kind="quantity", unit="\u00b0C")
COOLING = Column(name="Cooling method", description="how the battery is cooled, a cooling method", kind="text")
AIR = "With forced air cooling the maximum temperature reached 77.5 \u00b0C at 2.5C."
PCM = "With PCM cooling the maximum temperature reached 92.1 \u00b0C at 2.5C."


def test_a_cell_holds_every_checked_value_with_its_condition(tmp_path):
    cell, _ = cell_of(tmp_path, [AIR, PCM], PEAK, {
        "forced air": listed(("77.5", "\u00b0C", "with forced air cooling")),
        "PCM": listed(("92.1", "\u00b0C", "PCM cooling, at a high rate"))})        # reworded: not all printed
    assert cell.status == "quote_verified"
    assert {(v.shown, v.condition, v.pages) for v in cell.values} == {
        ("77.5 \u00b0C", "With forced air cooling", "1"), ("92.1 \u00b0C", None, "2")}


def test_the_same_value_is_shown_once_with_all_its_pages(tmp_path):
    again = "The maximum temperature of 77.5\u00b0C is too high for a battery."
    cell, _ = cell_of(tmp_path, [AIR, again], PEAK, {
        "forced air": listed(("77.5", "\u00b0C", None), ("77.5 \u00b0C", None, None)), "too high": listed(("77.5", "\u00b0C", None))})
    [value] = cell.values
    assert sorted(value.pages.split(", ")) == ["1", "2"] and len(value.sources) == 2


def test_one_sentence_can_give_several_values_and_is_marked_once(tmp_path):
    text = "The maximum temperatures were 42.0 \u00b0C and 51.9 \u00b0C at 1C and 1.5C."
    cell, _ = cell_of(tmp_path, [text], PEAK, {"42.0": listed(("42.0", "\u00b0C", None), ("51.9", "\u00b0C", None))})
    assert [v.shown for v in cell.values] == ["42.0 \u00b0C", "51.9 \u00b0C"]
    [(label, parts)] = cell.marks()
    assert label == "Maximum temperature: 42.0 \u00b0C; 51.9 \u00b0C" and parts[0].page_no == 1


def test_only_checked_values_are_in_the_cell(tmp_path):
    cell, llm = cell_of(tmp_path, [AIR], PEAK, {"forced air": listed(
        ("99", "\u00b0C", None), ("2.5C", "\u00b0C", None), ("77.5", "\u00b0C", None), ("", None, None))})
    assert [v.shown for v in cell.values] == ["77.5 \u00b0C"]
    assert [r.reason for r in cell.rejected] == ["value not in quote",
                                                 "C is a unit of discharge rate, but the column needs \u00b0C"]
    assert sum("Value: " in p for p in llm.prompts) == 1                       # code rejects those without the AI

    wrong_kind, _ = cell_of(tmp_path / "b", [AIR], COOLING, {"forced air": listed(("77.5", None, None))}, bad="77.5")
    assert wrong_kind.values == [] and wrong_kind.status == "unverified"
    assert wrong_kind.rejected[0].reason == "may not answer the column: something else"


def test_values_from_cited_papers_are_told_apart_and_come_last(tmp_path):
    other = "Rao et al. [7] found a maximum temperature for the battery of 60 \u00b0C, the highest reached."
    cell, _ = cell_of(tmp_path, [other, AIR], PEAK, {
        "Rao": listed(("60", "\u00b0C", None)), "forced air": listed(("77.5", "\u00b0C", None))})
    assert [(v.value, v.cites_other_work) for v in cell.values] == [("77.5", False), ("60", True)]


def test_nothing_listed_is_not_reported(tmp_path):
    cell, _ = cell_of(tmp_path, [AIR], BATTERY_COLUMNS[0], {})
    assert cell.status == "not_reported" and cell.evidence


def test_a_number_the_ai_overlooks_is_found_by_code_but_still_checked(tmp_path):
    text = "The maximum temperature reached 88.8 \u00b0C at 2.5C with a difference of 9.3 \u00b0C."
    cell, llm = cell_of(tmp_path, [text], PEAK, {"88.8": listed(("null", None, None))}, bad="9.3")
    assert [v.shown for v in cell.values] == ["88.8 \u00b0C"]                   # 2.5C is not even asked about
    assert [r.value for r in cell.rejected] == ["9.3 \u00b0C"] and len(llm.prompts) == 3


def test_the_ai_is_asked_again_for_words_it_left_out(tmp_path):
    text = "The cooling method of the battery uses heat pipes, hydrogels and paraffin."

    class Forgetful(CellLLM):
        def generate(self, prompt, **options):
            forgot = "Already listed: heat pipes\n" in prompt
            self.by_text = {"battery": listed(("hydrogels", None, None), ("wax", None, None)) if forgot else listed(("heat pipes", None, None))}
            return super().generate(prompt, **options)

    store, emb, vec = Store(tmp_path / "c.db"), FakeEmbedder(), MemoryVectorStore()
    chunks = save(store, "a", [text])
    vec.add("a", [c.chunk_id for c in chunks], emb.embed_passages([c.text for c in chunks]))
    retriever = Retriever(store, emb, vec, FakeReranker())
    cell = extract_cell(Forgetful({}), retriever, store, "a", COOLING)
    assert [v.value for v in cell.values] == ["heat pipes", "hydrogels"]
    assert [x.reason for x in cell.rejected] == ["value not in quote"]           # what it adds is checked like the rest


def test_a_group_the_ai_overlooks_is_found_by_code_but_still_checked(tmp_path):
    column = COOLING.model_copy(update={"groups": ["Forced air", "PCM", "Spray"]})
    cell, _ = cell_of(tmp_path, [AIR, PCM], column, {}, bad="PCM")
    assert [v.value for v in cell.values] == ["forced air"]
    assert [x.value for x in cell.rejected] == ["PCM"]


def test_an_unreadable_reply_does_not_lose_the_other_values(tmp_path):
    cell, _ = cell_of(tmp_path, [AIR, PCM], COOLING, {"forced air": "broken", "PCM": listed(("PCM cooling", None, None))})
    assert [v.value for v in cell.values] == ["PCM cooling"]


def test_spellings_of_one_method_are_one_value(tmp_path):
    pages = ["Forced air is a cooling method for the battery cell.", "The battery cell has forced-air cooling as its method."]
    cell, _ = cell_of(tmp_path, pages, BATTERY_COLUMNS[1], {
        "Forced air is": listed(("Forced air", None, None)), "as its": listed(("forced-air cooling", None, None))})
    assert [(v.value, len(v.sources)) for v in cell.values] == [("forced-air cooling", 2)]


def test_same_value_key():
    assert same_value_key("88.8 \u00b0C") == same_value_key("88.8\u00b0C") != same_value_key("8.88 \u00b0C")
    assert same_value_key("Forced-air cooling") == same_value_key("forced air cooling")
    assert same_value_key("1.0-2.0C") != same_value_key("1.02.0C") and same_value_key("1,800") == same_value_key("1800")


def test_ask_shows_only_exact_sentences(setup):
    store, retriever = setup
    llm = FakeLLM(*['{"sentence_says": "Immersion cooling is best.", "answers": true}'] * 9)
    answer = answer_question("immersion cooling temperature", retriever, store, llm, k=2)
    quote = answer.quotes[0]
    assert not any("best" in q.check.printed for q in answer.quotes)            # the AI's own words
    assert quote.check.printed == "Immersion cooling kept LFP cells below 40 \u00b0C."
    assert quote.title == "Paper a" and quote.check.page_label == "1"


def test_one_failed_cell_does_not_lose_the_others(setup, tmp_path, monkeypatch, capsys):
    import argparse

    from lattice import cli_rag, rag
    from lattice.config import Settings
    from lattice.errors import LLMUnavailable

    store, retriever = setup

    class LLM(FakeLLM):
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def generate(self, prompt, **options):
            if "Column: Chemistry" in prompt:
                raise LLMUnavailable("The AI took too long to reply")
            self.replies = ['{"values": []}' if "Passage: " in prompt else '{"value_is": "x", "fits": true}']
            return super().generate(prompt, **options)

    monkeypatch.setattr("lattice.llm.ollama.OllamaLLM", LLM)
    monkeypatch.setattr(rag, "make_retriever", lambda *a, **k: retriever)
    parser = argparse.ArgumentParser()
    cli_rag.add_commands(parser.add_subparsers(dest="command"))
    out = tmp_path / "cells.csv"
    cli_rag.run(parser.parse_args(["extract", "--no-highlight", "--csv", str(out)]), Settings(_env_file=None))
    assert "failed (The AI took too long" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8-sig")
    assert text.count("failed") == 1 and all(f",{c.name}," in text for c in BATTERY_COLUMNS) and "quote_verified" in text
