from arabic_commands.schema import canonical, validate_record

INSTALLATIONS = {
    "LIGHT": {"KITCHEN", "BATHROOM", "ROOM1"},
    "FAN": {"BEDROOM", "ROOM2"},
    "AC": {"BEDROOM", "ROOM1"},
    "TV": {"LIVING_ROOM", "ROOM1"},
    "BELL": {"KITCHEN"},
}


def test_null_enum_and_number_rules():
    assert validate_record(canonical("CLARIFY"), INSTALLATIONS).reason == "CLARIFY"
    assert validate_record(canonical("CLARIFY", "TURN_ON"), INSTALLATIONS).reason == "NULL_RULE"
    assert validate_record(canonical("UNSUPPORTED", number=24), INSTALLATIONS).reason == "NULL_RULE"
    assert validate_record(canonical("OK", None, "LIGHT", "KITCHEN"), INSTALLATIONS).reason == "ENUM_OR_NONE"
    assert validate_record({**canonical("OK", "TURN_ON", "LIGHT", "KITCHEN"), "value": 1}, INSTALLATIONS).reason == "SCHEMA"
    assert validate_record(canonical("OK", "SET", "AC", "BEDROOM", None), INSTALLATIONS).reason == "NUMBER_RULE"
    assert validate_record(canonical("OK", "TURN_ON", "LIGHT", "KITCHEN", 5), INSTALLATIONS).reason == "NUMBER_RULE"
    assert validate_record(canonical("OK", "SET", "LIGHT", "KITCHEN", True), INSTALLATIONS).reason == "NUMBER_RULE"


def test_installation_capabilities_and_ranges():
    not_inst = validate_record(canonical("OK", "TURN_OFF", "FAN", "KITCHEN"), INSTALLATIONS)
    assert not not_inst.executable and not_inst.reason == "NOT_INSTALLED"

    bell_set = validate_record(canonical("OK", "SET", "BELL", "KITCHEN", 3), INSTALLATIONS)
    assert not bell_set.executable and bell_set.reason == "UNSUPPORTED_CAPABILITY"

    bell_inc = validate_record(canonical("OK", "INCREASE", "BELL", "KITCHEN"), INSTALLATIONS)
    assert not bell_inc.executable and bell_inc.reason == "UNSUPPORTED_CAPABILITY"

    ac_oob = validate_record(canonical("OK", "SET", "AC", "ROOM1", 5), INSTALLATIONS)
    assert not ac_oob.executable and ac_oob.reason == "OUT_OF_RANGE"

    light_oob = validate_record(canonical("OK", "SET", "LIGHT", "ROOM1", 24), INSTALLATIONS)
    assert not light_oob.executable and light_oob.reason == "OUT_OF_RANGE"

    assert validate_record(canonical("OK", "TURN_ON", "LIGHT", "KITCHEN"), INSTALLATIONS).executable
    assert validate_record(canonical("OK", "SET", "AC", "ROOM1", 24), INSTALLATIONS).executable
    assert validate_record(canonical("OK", "INCREASE", "TV", "ROOM1"), INSTALLATIONS).executable
    assert validate_record(canonical("OK", "TURN_ON", "BELL", "KITCHEN"), INSTALLATIONS).executable
