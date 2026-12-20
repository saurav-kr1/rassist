import pytest

pytest.importorskip("pymupdf")

from rag_helpers import make_pdf

from lattice.ingest.pdf import parse_pdf

BODY = "Immersion cooling kept the LFP pack below 40 C during fast charging. " * 6


def test_repeated_header_removed_but_high_body_text_kept(tmp_path):
    # body text starts at 45 pt (top 6% of the page), like many journals; the header repeats
    pages = [{"header": f"Journal of Power Sources 123 (2026) {n}", "left": BODY, "top": 45}
             for n in range(1, 4)]
    parsed = parse_pdf(make_pdf(tmp_path / "a.pdf", pages))
    texts = [b.text for p in parsed.pages for b in p.blocks]
    assert len(parsed.pages) == 3
    assert all("Immersion cooling" in t for t in texts)          # body kept on every page
    assert not any("Journal of Power Sources" in t for t in texts)


def test_two_columns_read_left_then_right(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [{"full": "A wide title block that spans both columns of the page. " * 3, "left": "LEFT " * 40,
                                         "right": "RIGHT " * 40}])
    cols = [b.col for b in parse_pdf(pdf).pages[0].blocks]
    assert cols == ["full", "left", "right"]


def test_reference_list_is_cut(tmp_path):
    pdf = make_pdf(tmp_path / "c.pdf", [{"left": BODY}, {"full": "References", "left": "[1] A. Rao, 2020."}])
    texts = [b.text for p in parse_pdf(pdf).pages for b in p.blocks]
    assert not any("Rao" in t for t in texts)
    assert len(parse_pdf(pdf).pages) == 2                       # page numbers keep their meaning


def test_empty_pdf_flagged_for_ocr(tmp_path):
    parsed = parse_pdf(make_pdf(tmp_path / "d.pdf", [{}]))
    assert parsed.needs_ocr
