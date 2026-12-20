from lattice.ingest.normalise import match_key, normalise


def test_ligatures_dashes_quotes_and_spaces():
    norm, _ = normalise("ef\ufb01cient  \u2212 20\u00a0\u00b0C \u201cfast\u201d   charging\n")
    assert norm == 'efficient - 20 \u00b0C "fast" charging'


def test_hyphen_at_line_end_joins_the_word():
    assert normalise("tempera-\nture rise")[0] == "temperature rise"
    assert normalise("LFP-\nNMC cells")[0] == "LFP-\nNMC cells".replace("\n", " ")   # capital: keep hyphen


def test_every_normalised_char_maps_back_to_raw():
    raw = "The \ufb01rst cell\u2014at  45 \u00b0C\u2014lasted 1,800 cycles."
    norm, to_raw = normalise(raw)
    assert len(norm) == len(to_raw)
    i = norm.index("1,800")
    assert raw[to_raw[i]:to_raw[i + 4] + 1] == "1,800"
    j = norm.index("first")
    assert raw[to_raw[j]] == "\ufb01"                        # "fi" both map to the ligature


def test_match_key_ignores_case_and_spacing():
    assert match_key("Cycle  LIFE\nwas 1800") == match_key("cycle life was 1800")
