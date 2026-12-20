from lattice.ingest.sections import section_of


def test_numbered_and_plain_headings():
    assert section_of("2. Experimental") == "Methods"
    assert section_of("RESULTS AND DISCUSSION") == "Results"
    assert section_of("4 Conclusions") == "Conclusion"
    assert section_of("Abstract: Immersion cooling keeps cells cool.") == "Abstract"


def test_body_text_is_not_a_heading():
    assert section_of("The results show that immersion cooling keeps cells below 40 C.") is None
    assert section_of("Results") == "Results"
