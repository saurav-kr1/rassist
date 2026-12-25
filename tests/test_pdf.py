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


def line(*parts):
    """A one-line block; a part in a tuple is printed raised."""
    from lattice.ingest.normalise import normalise
    from lattice.ingest.pdf import block_text

    spans = [{"text": p if isinstance(p, str) else p[0], "font": "Times", "flags": int(not isinstance(p, str))}
             for p in parts]
    return normalise(block_text({"lines": [{"spans": spans}]}))[0]


def test_every_way_of_printing_a_degree_sign():
    for c in ("\u00b0C", "\u2103", "\u00baC", "\u02daC", "\u25e6C", "\u2218C", "oC", "\x01C", "\uf0b0C", "\ufffdC"):
        assert line(f"at 45 {c} for") == "at 45 \u00b0C for", repr(c)
    for raised in ("o", "0", "\u2218", "\u00b0", "\u00ba"):
        assert line("at 45 ", (raised,), "C for") == "at 45 \u00b0C for", repr(raised)
    assert line("at 5C and 0.5 C") == "at 5C and 0.5 C"                 # discharge rates stay as they are


def test_powers_are_kept_and_citations_dropped():
    assert line("10 W/m", ("2",), "K") == "10 W/m^(2)K" == line("10 W/m\u00b2K")
    assert line("5 cm", ("3",)) == "5 cm^(3)" and line("R", ("2",), " = 0.9") == "R^(2) = 0.9"
    assert line("W m", ("-2",), " K", ("\u22121",)) == "W m^(-2) K^(-1)"
    assert line("2 \u00d7 10\u207b\u00b3 m") == "2 \u00d7 10^(-3) m"
    for before, raised in (("of the system", "2"), ("cooling", "26"), ("LFP", "3,4"), ("at 2C", "3"), ("them", "2")):
        assert line(before, (raised,), " and") == f"{before} and"


def test_font_that_draws_signs_for_digits():
    from lattice.ingest.pdf import span_texts

    spans = [{"text": "W m", "font": "AdvTimes", "flags": 4}, {"text": "2", "font": "AdvP586B", "flags": 5},
             {"text": "2", "font": "AdvTimes", "flags": 5}]
    assert span_texts({"spans": spans}) == "W m^(\u22122)"
    spans = [{"text": "6", "font": "AdvP586B", "flags": 4}, {"text": "0.5", "font": "AdvTimes", "flags": 4}]
    assert span_texts({"spans": spans}) == "\u00b10.5"
