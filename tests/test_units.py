import pytest

from lattice.trust.value import find_value

DROP, PEAK = "Temperature reduction", "Maximum temperature"


@pytest.mark.parametrize("value, quote, unit, about, shown", [
    ("323", "The peak was 323 K.", "\u00b0C", PEAK, "= 49.85 \u00b0C"),
    ("5", "It was 5 K lower than before.", "\u00b0C", DROP, "= 5 \u00b0C"),               # a difference, not -268 \u00b0C
    ("104", "The cells reached 104 \u00b0F.", "\u00b0C", PEAK, "= 40 \u00b0C"),
    ("53.6", "It can reach 53.6 \u00b0F, and the temperature difference is large.", "\u00b0C", PEAK, "= 12 \u00b0C"),
    ("9", "The temperature dropped by 9 \u00b0F.", "\u00b0C", DROP, "= 5 \u00b0C"),
    ("-20", "Tested at -20 \u00b0C.", "K", "Test temperature", "= 253.15 K"),
    ("-20 to 60 \u00b0C", "Tested from -20 to 60 \u00b0C.", "K", "Test temperature", "= 253.15 to 333.15 K"),
    ("20-60 \u00b0C", "Tested at 20-60 \u00b0C.", "K", "Test temperature", "= 293.15 to 333.15 K"),
    ("45", "The cells were stored at 45 C.", "K", "Test temperature", "= 318.15 K"),     # lost degree sign
    ("5-8 \u00b0C", "It stayed 5-8 \u00b0C lower.", "K", DROP, "= 5 to 8 K"),
    ("4900", "The capacity is 4900 mAh.", "Ah", "Capacity", "= 4.9 Ah"),
    ("1,234,567", "It used 1,234,567 mW.", "W", "Power", "= 1234.567 W"),
    ("100", "It ran for 100 minutes.", "h", "Time", "\u2248 1.6667 h"),
    ("180", "The flow was 180 L/h.", "mL/min", "Flow", "= 3000 mL/min"),
    ("300", "It stores 300 J/g.", "Wh/kg", "Energy", "\u2248 83.333 Wh/kg"),
    ("50", "The cost was 50 W/m^(2).", "kW/m\u00b2", "Heat flux", "= 0.05 kW/m\u00b2"),
])
def test_values_are_converted(value, quote, unit, about, shown):
    amount = find_value(value, quote, expected=unit, about=about).amount
    assert amount.shown == shown and not amount.same


@pytest.mark.parametrize("value, quote, unit, about", [
    ("5", "It was at 5 K.", "\u00b0C", PEAK),                                            # temperature or difference?
    ("104", "The temperature increased to 104 \u00b0F.", "\u00b0C", PEAK),
    ("104", "The temperature dropped from 104 \u00b0F to 95 \u00b0F.", "\u00b0C", DROP),
    ("20", "Tested at -20 \u00b0C.", "K", "Test temperature"),                          # the minus was left out
    ("25 \u00b1 2 \u00b0C", "Tested at 25 \u00b1 2 \u00b0C.", "K", "Test temperature"),
    ("150", "The cell has 150 Wh kg-1.", "kWh", "Energy"),                          # Wh is only half of the unit
    ("1.2", "The specific heat is 1.2 J/g \u00b0C.", "Wh/kg", "Energy"),
    ("5", "It warms at 5 \u00b0C/min.", "K", "Heating"),
    ("2", "The flow was 2 kg/s.", "mL/min", "Flow"),                                # needs the density
    ("3", "It lasted 3 months.", "h", "Life"),                                      # months differ in length
    ("5", "It took 5 min.", "s or h", "Time"), ("5", "It took 5 min.", None, "Time"),
])
def test_unsure_values_are_left_alone(value, quote, unit, about):
    assert find_value(value, quote, expected=unit, about=about).amount is None


def test_a_value_already_in_the_unit_is_the_same():
    amount = find_value("1,800", "It lasted 1,800 cycles.", expected="cycles").amount
    assert amount.same and amount.text == "1800"
    assert find_value("2", "It took 2 hours.", expected="h").amount.same
