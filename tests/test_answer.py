from rag_helpers import FakeEmbedder, FakeLLM, FakeReranker
from test_store import save

from lattice.answer.answer import answer_question, relevant
from lattice.answer.memory import AnswerMemory
from lattice.ingest.models import Chunk
from lattice.retrieve.hybrid import Hit, Retriever
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore


YES, NO = ('{"sentence_says": "x", "answers": %s}' % a for a in ("true", "false"))


class Judge(FakeLLM):
    """Rejects every sentence that has `bad` in it."""

    def __init__(self, bad="no such text"):
        super().__init__()
        self.bad = bad

    def generate(self, prompt, **options):
        self.replies = [NO if self.bad in prompt.split("Sentence: ")[1] else YES]
        return super().generate(prompt, **options)


class Ranker(FakeReranker):
    """Like the real one: sentences without a word of the question score below zero."""

    def score(self, query, texts):
        return [s or -9.0 for s in super().score(query, texts)]


def engine(tmp_path, papers, reranker=None):
    store, emb, vec = Store(tmp_path / "i.db"), FakeEmbedder(), MemoryVectorStore()
    for doc_id, pages in papers.items():
        chunks = save(store, doc_id, pages)
        vec.add(doc_id, [c.chunk_id for c in chunks], emb.embed_passages([c.text for c in chunks]))
    return Retriever(store, emb, vec, reranker or Ranker()), store


def ask(tmp_path, pages, question="temperature", llm=None):
    answer = answer_question(question, *engine(tmp_path, {"a": pages}), llm or Judge())
    return [(q.check.page_label, q.check.printed) for q in answer.quotes]


FULL = "With natural convection (Fig. 3), the maximum temperature reaches 88.8 °C at 2.5C."


def test_the_whole_sentence_is_shown(tmp_path):
    assert ask(tmp_path, [f"The module was tested. {FULL} Forced air was better."]) == [("1", FULL)]


def test_sentence_over_two_pages_is_shown_whole(tmp_path):
    pages = ["Cells were aged. The temperature of the cells rose to", "60 °C after ten cycles. Then it fell."]
    assert ask(tmp_path, pages) == [("1-2", "The temperature of the cells rose to 60 °C after ten cycles.")]


def test_only_checked_answers_are_ever_reported(tmp_path):
    pages = ["The temperature of the pump was 90 °C. Nothing else was measured here.", "The temperature of the cell was 50 °C."]
    retriever, store = engine(tmp_path, {"a": pages})
    llm, seen = Judge(bad="pump"), []

    def progress(answer, n, total):
        assert len(answer.quotes) + answer.off_topic == n - 1 == len(llm.prompts)       # each one was checked
        seen.append((n, total, [q.check.printed for q in answer.quotes]))

    answer = answer_question("temperature", retriever, store, llm, progress=progress)
    assert [q.check.printed for q in answer.quotes] == ["The temperature of the cell was 50 °C."]
    assert answer.off_topic == 1 and [s[:2] for s in seen] == [(1, 2), (2, 2)]
    assert not any("pump" in text for s in seen for text in s[2])


def test_one_paper_does_not_crowd_out_another(tmp_path):
    many = [f"The peak temperature of cell {n} was high. " + "Nothing else was measured here. " * 4 for n in range(12)]
    retriever, store = engine(tmp_path, {"a": many, "b": ["A temperature of 50 °C was seen."]})
    llm = Judge()
    answer = answer_question("peak temperature", retriever, store, llm)
    assert {q.doc_id for q in answer.quotes} == {"a", "b"} and len(llm.prompts) == 8


def hits(*scores, reranked=True):
    chunk = Chunk(chunk_id="a:p1:c0", doc_id="a", page_no=1, section=None, start=0, end=1, text="x", n_tokens=1, bboxes=[])
    return [Hit(chunk=chunk, score=s, reranked=reranked) for s in scores]


def test_number_of_passages_depends_on_relevance():
    assert len(relevant(hits(8.3, 7, 6.4, 5, 3.4, 3.2, -1))) == 5      # far behind the best: left out
    assert len(relevant(hits(2.1, 1.8, -0.8, -3))) == 3
    assert relevant(hits(-4.6, -7.9)) == [] == relevant([])            # nothing is about the question
    assert len(relevant(hits(0.03, 0.02, reranked=False))) == 2


def test_ai_is_not_asked_when_nothing_is_relevant(tmp_path):
    class Unrelated(FakeReranker):
        def score(self, query, texts): return [-9.0] * len(texts)

    llm = Judge()
    assert answer_question("cake", *engine(tmp_path, {"a": ["Cells."]}, Unrelated()), llm).passages == 0
    assert llm.prompts == []


def test_ask_saves_a_highlighted_copy(tmp_path, monkeypatch, capsys):
    import argparse

    import pytest
    pymupdf = pytest.importorskip("pymupdf")
    from rag_helpers import make_pdf

    from lattice import cli_rag, rag
    from lattice.config import Settings
    from lattice.ingest.indexer import index_documents
    from lattice.ingest.sources import FolderSource

    make_pdf(tmp_path / "papers" / "a.pdf", [{"left": "Nothing here."}, {"left": "The peak temperature was 50 C."}])
    store, emb, vec = Store(tmp_path / "index" / "lattice.db"), FakeEmbedder(), MemoryVectorStore()
    index_documents(FolderSource(tmp_path / "papers").documents(), store, vec, emb, source="folder")

    class LLM(FakeLLM):
        def __init__(self): super().__init__(YES)
        def __enter__(self): return self
        def __exit__(self, *_): pass

    monkeypatch.setattr("lattice.llm.ollama.OllamaLLM", LLM)
    monkeypatch.setattr(rag, "make_retriever", lambda *a, **k: Retriever(store, emb, vec, FakeReranker()))
    monkeypatch.setattr(cli_rag, "HIGHLIGHT_DIR", tmp_path / "out")
    parser = argparse.ArgumentParser()
    cli_rag.add_commands(parser.add_subparsers(dest="command"))
    cli_rag.run(parser.parse_args(["ask", "What was the peak temperature?"]),
                Settings(_env_file=None, index_dir=tmp_path / "index", answers_path=tmp_path / "answers.json"))

    [copy] = (tmp_path / "out").glob("ask-*.pdf")
    assert str(copy) in capsys.readouterr().out
    with pymupdf.open(copy) as doc:
        assert [len(list(page.annots())) for page in doc] == [0, 1]


COMPACT = "The structure of the pack for this use is simple and compact."
ITS = "Its temperature is lower than that of the others."


def test_answer_grows_over_the_sentences_that_belong_to_it(tmp_path):
    more = "A lower temperature also helps the cells."
    page = f"The pump was new. {COMPACT} {{}} Nothing else was measured here."
    assert ask(tmp_path, [page.format(more)]) == [("1", more)]                    # the one before is not about it
    assert ask(tmp_path / "b", [page.format(f"{ITS} {more}")]) == [("1", f"{COMPACT} {ITS} {more}")]    # "Its"


def test_a_contrast_is_shown_with_what_it_contrasts(tmp_path):
    air, but = "Forced air reaches its cooling limit here.", "Nevertheless, the temperature stays at 77 °C."
    assert ask(tmp_path, [f"The pump was new. {air} {but}"]) == [("1", f"{air} {but}")]


def test_connected_lines_stay_together_up_to_the_conclusion(tmp_path):
    its, gap = "Its pressure drop is lower too.", "The uniformity can also be improved by design."
    first, so = "This design keeps the temperature low.", "So, the temperature is no longer a problem."
    page = f"The pump was new. {first} {its} {gap} {so} Nothing else was measured here."
    assert ask(tmp_path, [page]) == [("1", f"{first} {its} {gap} {so}")]


def test_a_sentence_that_only_announces_a_study_is_not_an_answer(tmp_path):
    assert ask(tmp_path, ["The effects of the flow rate on the temperature were investigated."]) == []


def test_long_runs_are_split_without_showing_a_line_twice(tmp_path):
    lines = [f"The temperature of cell number {n} was measured with a thermocouple in the usual way." for n in range(30)]
    found = [text for _, text in ask(tmp_path, [" ".join(lines)])]
    assert found and all(len(text) <= 900 for text in found)
    assert all(sum(line in text for text in found) <= 1 for line in lines)


def test_a_caption_is_not_an_answer(tmp_path):
    page = f"Figure 10. Relation between the temperature and the flow. {ITS} Nothing else was measured here."
    assert ask(tmp_path, [page]) == [("1", ITS)]


def test_checked_answers_are_remembered_until_something_changes(tmp_path):
    retriever, store = engine(tmp_path, {"a": [FULL]})
    memory, path = AnswerMemory(tmp_path / "answers.json"), tmp_path / "answers.json"
    key = memory.key("What temperature?", store, "m")
    assert memory.get(key) is None
    answer = answer_question("temperature", retriever, store, Judge())
    memory.put(key, answer)
    assert AnswerMemory(path).get(memory.key(" what  Temperature ", store, "m")) == answer
    assert memory.get(memory.key("What temperature?", store, "other model")) is None
    save(store, "b", ["A new paper."])
    assert memory.get(memory.key("What temperature?", store, "m")) is None
    path.write_text("damaged")
    assert memory.get(key) is None
