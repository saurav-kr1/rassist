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
                   '"quote": "reached a cycle life of 1,800 cycles", "page": 2, "not_reported": false}')
    cell = extract_cell(good, retriever, store, "a", BATTERY_COLUMNS[3])
    assert cell.status == "quote_verified" and cell.evidence
    invented = FakeLLM('{"value": "2500", "quote": "reached a cycle life of 2,500 cycles", "page": 2}')
    assert extract_cell(invented, retriever, store, "a", BATTERY_COLUMNS[3]).status == "unverified"
    none = FakeLLM('{"not_reported": true}')
    assert extract_cell(none, retriever, store, "a", BATTERY_COLUMNS[0]).status == "not_reported"


def test_answer_guard_removes_citations_to_missing_passages(setup):
    store, retriever = setup
    llm = FakeLLM("Immersion cooling kept cells below 40 \u00b0C [1][9].", "Still wrong [9].")
    answer = answer_question("immersion cooling temperature", retriever, store, llm, k=2)
    assert "[9]" not in answer.text and answer.removed_citations == [9]
    assert answer.cited == [] or all(1 <= n <= 2 for n in answer.cited)
    assert answer.sources[0].title == "Paper a"


def test_answer_not_found(setup):
    store, retriever = setup
    answer = answer_question("cooling", retriever, store, FakeLLM("NOT FOUND"))
    assert not answer.found and answer.sources == []
