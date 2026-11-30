from arabic_commands.schema import canonical, validate_record

INSTALLATIONS = {"LIGHT": {"KITCHEN", "BATHROOM"}, "FAN": {"BEDROOM"}, "AC": set()}


def test_null_and_enum_rules():
    assert validate_record(canonical("CLARIFY"), INSTALLATIONS).reason == "CLARIFY"
    assert validate_record(canonical("CLARIFY", "TURN_ON"), INSTALLATIONS).reason == "NULL_RULE"
    assert validate_record(canonical("OK", None, "LIGHT", "KITCHEN"), INSTALLATIONS).reason == "ENUM_OR_NONE"
    assert validate_record({**canonical("OK", "TURN_ON", "LIGHT", "KITCHEN"), "value": 1}, INSTALLATIONS).reason == "SCHEMA"


def test_not_installed_is_semantically_ok():
    target = canonical("OK", "TURN_OFF", "FAN", "KITCHEN")
    verdict = validate_record(target, INSTALLATIONS)
    assert not verdict.executable and verdict.reason == "NOT_INSTALLED"
    assert validate_record(canonical("OK", "TURN_ON", "LIGHT", "KITCHEN"), INSTALLATIONS).executable
