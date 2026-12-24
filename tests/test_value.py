import pytest

from lattice.trust.value import find_value

RATE = "At a discharge rate of 0.5C, the maximum temperature increases by only 6.5°C."
LIFE = "The LFP cells reached 80% capacity after 1,800 cycles at 45 C."


@pytest.mark.parametrize("value, quote, printed", [
    ("1800", LIFE, "1,800"), ("1,800 Cycles", LIFE, "1,800 cycles"), ("lfp", LIFE, "LFP"), ("0.5 C", RATE, "0.5C"),
    ("800", LIFE, None), ("5", RATE, None), ("about 1800", LIFE, None), ("LFP battery", LIFE, None),
    ("cell", LIFE, None), ("", LIFE, None),
])
def test_value_must_be_printed_word_for_word(value, quote, printed):
    found = find_value(value, quote)
    assert (found.text if found else None) == printed


@pytest.mark.parametrize("value, quote, expected, about, ok", [
    ("6.5", RATE, "C", "Discharge rate", False), ("0.5", RATE, "C", "Discharge rate", True),
    ("6.5", RATE, "°C", "Temperature rise", True), ("0.5", RATE, "%", "Loss", False),
    ("45", LIFE, "°C", "Test temperature", True),            # degree sign lost in the PDF
    ("6.5", RATE, "C", "Peak temperature", True),            # user typed C for °C
    ("80", LIFE, "cycles", "Cycle life", False), ("1800", LIFE, "cycles", "Cycle life", True),
    ("6.5", RATE, "°C or W", "Effect", True), ("6.5", RATE, "widgets", "?", True), ("6.5", RATE, None, "", True),
])
def test_unit_printed_next_to_the_number(value, quote, expected, about, ok):
    found = find_value(value, quote, unit=expected, expected=expected, about=about)
    assert (found.problem is None) == ok


def test_the_fitting_occurrence_is_chosen_and_made_up_units_are_dropped():
    quote = "Between 2 V and 2 h of rest, in 15 tests."
    assert find_value("2", quote, expected="h").unit == "h"
    assert find_value("15", quote, unit="kg").unit is None


@pytest.mark.parametrize("value, quote, expected, ok", [
    ("45", "The cells were stored at 45 C for a week.", "C", False),              # lost degree sign
    ("45", "The cells were discharged at 45 C.", "C", False),                     # could be either: warn
    ("45", "The cells were discharged at 45 C.", "\u00b0C", False),
    ("2", "The cells were discharged at 2C.", "C", True),
    ("2", "The maximum temperature at 2C was high.", "C", True),
    ("5", "The temperature rose by 5 C.", "C", False),
    ("2", "The maximum temperature at 2C was high.", "\u00b0C", False),
    ("20", "At 20C the pack reached 60 \u00b0C.", "C", True),                       # degree signs do survive here
])
def test_c_with_or_without_its_degree_sign(value, quote, expected, ok):
    assert (find_value(value, quote, expected=expected, about="x").problem is None) == ok


def test_units_with_powers():
    quote = "The coefficient was 10 W/m^(2)K over an area of 5 cm^(2)."
    assert find_value("10", quote, expected="W/(m\u00b2\u00b7K)").problem is None
    assert find_value("10", quote, expected="W/mK").problem
    assert find_value("5", quote, expected="cm\u00b2").unit == "cm^(2)"
