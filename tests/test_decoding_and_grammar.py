from arabic_commands.decoding import allowed, parse
from arabic_commands.schema import canonical


def test_fixed_grammar():
    assert allowed([]) == ["<OK>", "<CLARIFY>", "<UNSUPPORTED>"]
    assert parse(["<OK>", "<TURN_ON>", "<LIGHT>", "<KITCHEN>", "<END>"]) == canonical("OK", "TURN_ON", "LIGHT", "KITCHEN")
    assert parse(["<CLARIFY>", "<END>"]) == canonical("CLARIFY")
    assert parse(["<UNSUPPORTED>", "<END>"]) == canonical("UNSUPPORTED")
    assert parse(["<OK>", "<TURN_ON>", "<END>"]) is None
    assert parse(["<OK>", "[PAD]", "<LIGHT>", "<KITCHEN>", "<END>"]) is None
    assert parse(["<OK>", "<TURN_ON>", "<LIGHT>", "<KITCHEN>"]) is None
