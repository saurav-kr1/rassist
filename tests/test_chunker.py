from lattice.ingest.chunker import approx_tokens, chunk_page
from lattice.ingest.models import ParsedPage, ParsedPdf, Block
from lattice.ingest.pages import build_pages


def page_from(blocks: list[str], page_no: int = 1):
    parsed = ParsedPdf(pages=[ParsedPage(page_no=page_no, blocks=[
        Block(text=t, bbox=(0, i * 10, 100, i * 10 + 9), col="left") for i, t in enumerate(blocks)])])
    return build_pages(parsed)[0]


SENT = "The pack was cycled at 45 C and kept its capacity well. "


def test_chunks_respect_the_token_limit_and_overlap():
    page = page_from([SENT * 40])
    chunks = chunk_page("d1", page, max_tokens=60, overlap=20)
    assert len(chunks) > 3
    assert all(c.n_tokens <= 60 for c in chunks)
    assert chunks[0].end > chunks[1].start                      # consecutive chunks overlap


def test_chunk_text_is_exactly_the_page_text_at_its_offsets():
    page = page_from(["Intro text here. " * 5, SENT * 10])
    for c in chunk_page("d1", page, max_tokens=50, overlap=10):
        assert page.norm_text[c.start:c.end] == c.text
        assert c.chunk_id.startswith("d1:p1:c")


def test_new_section_starts_a_new_chunk():
    page = page_from(["Short intro. Another line.", "2. Results", "Cycle life was 1800 cycles."])
    chunks = chunk_page("d1", page, max_tokens=400)
    assert [c.section for c in chunks] == [None, "Results"]


def test_one_huge_sentence_is_split():
    page = page_from(["word " * 600])
    chunks = chunk_page("d1", page, max_tokens=100, overlap=0)
    assert len(chunks) >= 6 and all(c.n_tokens <= 100 for c in chunks)


def test_approx_tokens_counts_words_and_punctuation():
    assert approx_tokens("Cycle life: 1,800 cycles.") >= 6
