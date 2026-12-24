import pytest
from pydantic import BaseModel
from rag_helpers import FakeEmbedder, FakeLLM, FakeReranker
from test_store import save

from lattice.answer.answer import answer_question
from lattice.errors import StructuredOutputError
from lattice.llm.structured import extract_json, generate_json
from lattice.matrix.extract import extract_cell
from lattice.matrix.schema import BATTERY_COLUMNS
from lattice.retrieve.hybrid import Retriever
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore
from lattice.trust.quote import check_quote


FITS = '{"value_is": "a cycle life", "fits": true}'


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


def test_extract_cell_verified_and_not_reported(setup):
    store, retriever = setup
    good = FakeLLM('{"value": "1800", "unit": "cycles", "condition": "45 \u00b0C", '
                   '"quote": "reached a cycle life of 1,800 cycles", "page": 2, "not_reported": false}', FITS)
    cell = extract_cell(good, retriever, store, "a", BATTERY_COLUMNS[3])
    assert cell.status == "quote_verified" and cell.evidence
    invented = FakeLLM('{"value": "2500", "quote": "reached a cycle life of 2,500 cycles", "page": 2}', '{"not_reported": true}')
    assert extract_cell(invented, retriever, store, "a", BATTERY_COLUMNS[3]).status == "unverified"
    none = FakeLLM('{"not_reported": true}')
    assert extract_cell(none, retriever, store, "a", BATTERY_COLUMNS[0]).status == "not_reported"


def test_cell_without_a_value_is_asked_again_and_never_verified(setup):
    store, retriever = setup
    no_value = '{"quote": "reached a cycle life of 1,800 cycles", "page": 2, "value": null}'
    full = '{"quote": "reached a cycle life of 1,800 cycles", "page": 2, "value": "1800"}'
    llm = FakeLLM(no_value, full, FITS)
    assert extract_cell(llm, retriever, store, "a", BATTERY_COLUMNS[3]).status == "quote_verified"
    assert "gave no value" in llm.prompts[1] and "value" in llm.schemas[0]["required"]
    cell = extract_cell(FakeLLM(no_value, no_value), retriever, store, "a", BATTERY_COLUMNS[3])
    assert cell.status == "unverified" and cell.check.reason == "the AI gave no value"


def test_real_quote_with_the_wrong_kind_of_value_is_not_verified(setup):
    store, retriever = setup
    reply = '{"quote": "Immersion cooling kept LFP cells below 40 \u00b0C.", "page": 1, "value": "40"}'
    llm = FakeLLM(reply, '{"value_is": "a temperature", "fits": false}', reply)
    cell = extract_cell(llm, retriever, store, "a", BATTERY_COLUMNS[1])
    assert cell.status == "unverified" and cell.check.parts
    assert cell.check.reason == "may not answer the column: a temperature"
    assert "Cooling method" in llm.prompts[1] and "Value: 40" in llm.prompts[1]
    unreadable = extract_cell(FakeLLM(reply, "x", "x", "x", reply), retriever, store, "a", BATTERY_COLUMNS[1])
    assert unreadable.status == "unverified"


def test_wrong_unit_is_rejected_by_code_and_the_retry_is_used(setup):
    store, retriever = setup
    quote = "After testing at 45 \u00b0C the cells reached a cycle life of 1,800 cycles"
    wrong = f'{{"quote": "{quote}", "page": 2, "value": "45", "unit": "cycles"}}'      # the AI mislabels it
    right = f'{{"quote": "{quote}", "page": 2, "value": "1800", "unit": "cycles"}}'
    llm = FakeLLM(wrong, right, FITS)
    cell = extract_cell(llm, retriever, store, "a", BATTERY_COLUMNS[3])
    assert cell.status == "quote_verified"
    assert (cell.answer.value, cell.answer.unit) == ("1,800", "cycles")                # as printed
    assert "is a unit of temperature" in llm.prompts[1]
    kept = extract_cell(FakeLLM(wrong, '{"not_reported": true}'), retriever, store, "a", BATTERY_COLUMNS[3])
    assert kept.status == "unverified" and kept.answer.unit == "\u00b0C"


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
            return super().generate(prompt, **options)

    monkeypatch.setattr("lattice.llm.ollama.OllamaLLM", lambda: LLM(*['{"not_reported": true}'] * 3))
    monkeypatch.setattr(rag, "make_retriever", lambda *a, **k: retriever)
    parser = argparse.ArgumentParser()
    cli_rag.add_commands(parser.add_subparsers(dest="command"))
    out = tmp_path / "cells.csv"
    cli_rag.run(parser.parse_args(["extract", "--no-highlight", "--csv", str(out)]), Settings(_env_file=None))
    assert "failed (The AI took too long" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8-sig")
    assert text.count("not_reported") == 3 and text.count("failed") == 1
