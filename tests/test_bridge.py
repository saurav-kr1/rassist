"""Sentences that run over a page break: the bridge chunk, and the quote check on it."""

import pytest
from rag_helpers import FakeEmbedder, make_pdf

from lattice.ingest.chunker import chunk_pages
from lattice.ingest.models import Block, Document, ParsedPage, ParsedPdf
from lattice.ingest.pages import build_pages
from lattice.store.db import Store
from lattice.trust.quote import check_quote

START = "Cells were aged in a chamber. The LFP cells reached 80% capacity after"
REST = "1,800 cycles at 45 C. The NMC cells aged faster."
SENTENCE = "The LFP cells reached 80% capacity after 1,800 cycles at 45 C."


def parsed_from(*pages, first_page=4) -> ParsedPdf:
    """Each page is a list of blocks: text (body size, 10 pt) or (text, font size)."""
    return ParsedPdf(pages=[
        ParsedPage(page_no=n, blocks=[
            Block(text=b if isinstance(b, str) else b[0], bbox=(0, i * 10, 100, i * 10 + 9), col="left",
                  size=10 if isinstance(b, str) else b[1])
            for i, b in enumerate(blocks)])
        for n, blocks in enumerate(pages, start=first_page)])


def bridges(*pages, **options):
    chunks = chunk_pages("d", build_pages(parsed_from(*pages)), **options)
    return [c for c in chunks if c.chunk_id.endswith(":b")]


def store_with(tmp_path, *pages) -> Store:
    parsed = parsed_from(*pages)
    built = build_pages(parsed)
    store = Store(tmp_path / "i.db")
    store.save_document(Document(doc_id="d", path="x.pdf", title="T", source="folder", version="1"),
                        parsed, built, chunk_pages("d", built))
    return store


def test_unfinished_sentence_is_joined_and_cites_the_first_page():
    [bridge] = bridges([START], [REST])
    assert bridge.text == SENTENCE
    assert (bridge.chunk_id, bridge.page_no) == ("d:p4:b", 4)
    page = build_pages(parsed_from([START], [REST]))[0]
    assert page.norm_text[bridge.start:bridge.end] == "The LFP cells reached 80% capacity after"


@pytest.mark.parametrize("end, start", [
    ("The cells reached 80% capacity.", REST),                        # finished
    ("They were tested as shown (see Table 2).", REST),               # finished, inside a bracket
    ("The cells were aged in air", "However, the pack stayed cool."),  # new paragraph on the next page
    ("The cells were aged in air.", "3.2. Thermal results"),
    ("dT/dt = Q/(m Cp) (11)", "where Q is the heat produced."),        # equation, not a sentence
])
def test_no_bridge_without_an_unfinished_sentence(end, start):
    assert bridges([end], [start]) == []


def test_word_hyphenated_across_the_break_is_repaired():
    [bridge] = bridges(["The pack tempera-"], ["ture stayed below 40 C."])
    assert bridge.text == "The pack temperature stayed below 40 C."


def test_abbreviations_do_not_cut_the_sentence_short():
    [bridge] = bridges(["The loss reported by Rao et al."], ["[7] and in Fig. 3 was small. Next."])
    assert bridge.text == "The loss reported by Rao et al. [7] and in Fig. 3 was small."


def test_long_sentence_is_trimmed_around_the_break():
    [bridge] = bridges(["alpha " * 80 + "ended after"], ["1,800 cycles " + "omega " * 80], max_tokens=40)
    assert bridge.n_tokens <= 40
    assert "ended after 1,800 cycles" in bridge.text


@pytest.mark.parametrize("below, above", [
    (["Fig. 3. Setup of the cooling test."], []),
    (["Table 2. Cell data."], ["Figure 4: Pack temperature over time"]),
    (["* Corresponding author."], []),
    ([("Corresponding author at the School of Engineering.", 8)], []),   # only the small font gives it away
    ([("Voltage (V) 3.2 Mass of the cell (g) 70", 9)], [("Table 3 Limits of the cell", 9)]),
    (["3. Results"], []),
])
def test_captions_notes_and_tables_at_the_page_edges_are_skipped(below, above):
    [bridge] = bridges([START, *below], [*above, REST])
    assert bridge.text == SENTENCE


def test_repeated_page_header_is_not_taken_for_the_rest_of_the_sentence():
    pages = [["Rao et al. 3", "One."], ["Rao et al. 4", START], ["Rao et al. 5", REST]]
    assert [b.text for b in bridges(*pages)] == [SENTENCE]


def test_quote_over_two_pages(tmp_path):
    store = store_with(tmp_path, [START, "Fig. 3. Setup of the test."], [REST], ["Another page of text."])
    ok = check_quote(store, "d", SENTENCE, value="1800", page=4)
    assert ok.passed and ok.page_label == "4-5" and ok.raw_quote == SENTENCE
    assert [(p.page_no, p.text) for p in ok.parts] == [
        (4, "The LFP cells reached 80% capacity after"), (5, "1,800 cycles at 45 C.")]
    assert check_quote(store, "d", SENTENCE, value="1800", page=5).passed      # either page is right
    assert check_quote(store, "d", SENTENCE, value="1800", page=6).reason == "quote is on page 4-5, not page 6"
    assert check_quote(store, "d", SENTENCE, value="2000", page=4).reason == "value not in quote"
    invented = SENTENCE.replace("1,800", "2,000")
    assert check_quote(store, "d", invented, value="2000", page=4).reason == "quote not found in paper"


def test_quote_parts_of_a_hyphenated_word(tmp_path):
    store = store_with(tmp_path, ["The pack tempera-"], ["ture stayed below 40 C."])
    check = check_quote(store, "d", "pack temperature stayed below 40 C", value="40", page=4)
    assert check.passed
    assert [p.text for p in check.parts] == ["pack tempera-", "ture stayed below 40 C"]


def test_ai_is_told_both_pages(tmp_path):
    from lattice.matrix.extract import build_prompt
    from lattice.matrix.schema import BATTERY_COLUMNS
    from lattice.retrieve.hybrid import Hit

    [bridge] = store_with(tmp_path, [START], [REST]).bridges("d")
    assert "(page 4-5)" in build_prompt(BATTERY_COLUMNS[3], [Hit(chunk=bridge, score=1)])


def test_quote_is_highlighted_on_both_pages_of_a_copy(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from lattice.ingest.pdf import parse_pdf
    from lattice.trust.highlight import highlight_quotes

    pdf = make_pdf(tmp_path / "a.pdf", [{"left": START}, {"left": REST}, {"left": "Another page."}])
    original = pdf.read_bytes()
    parsed = parse_pdf(pdf)
    pages = build_pages(parsed)
    store = Store(tmp_path / "i.db")
    store.save_document(Document(doc_id="d", path=pdf, title="T", source="folder", version="1"),
                        parsed, pages, chunk_pages("d", pages))
    parts = check_quote(store, "d", SENTENCE, page=1).parts
    assert highlight_quotes(pdf, tmp_path / "out" / "a.pdf", [("Cycle life: 1800", parts)]) == []

    marked = []
    with pymupdf.open(tmp_path / "out" / "a.pdf") as doc:
        for page in doc:
            marked.append(" ".join(w[4] for annot in page.annots() for w in page.get_text("words")
                                   if annot.rect.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))))
    assert "80% capacity after" in marked[0] and "1,800 cycles at 45 C." in marked[1] and marked[2] == ""
    assert pdf.read_bytes() == original


def test_real_pdf_with_a_small_print_footnote(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from lattice.ingest.indexer import index_documents
    from lattice.ingest.sources import FolderSource
    from lattice.store.vectors import MemoryVectorStore

    path = make_pdf(tmp_path / "papers" / "a.pdf", [{"left": START}, {"left": REST}])
    with pymupdf.open(path) as doc:
        doc[0].insert_text((50, 790), "Corresponding author at the School of Engineering.", fontsize=6)
        doc.save(tmp_path / "papers" / "b.pdf")
    path.unlink()

    store = Store(tmp_path / "i.db")
    index_documents(FolderSource(tmp_path / "papers").documents(), store, MemoryVectorStore(),
                    FakeEmbedder(), source="folder")
    [doc_id] = store.doc_ids()
    assert [b.text for b in store.bridges(doc_id)] == [SENTENCE]
    assert check_quote(store, doc_id, SENTENCE, value="1,800", page=1).passed
