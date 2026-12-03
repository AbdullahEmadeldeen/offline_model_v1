"""Canonical records, capability rules, and mock installation validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

STATUSES = ("OK", "CLARIFY", "UNSUPPORTED")
ACTIONS = ("TURN_ON", "TURN_OFF", "SET", "INCREASE", "DECREASE")
DEVICES = ("LIGHT", "FAN", "AC", "TV", "BELL")
ROOMS = (
    "LIVING_ROOM",
    "BEDROOM",
    "KIDS_ROOM",
    "KITCHEN",
    "BATHROOM",
    "ROOM1",
    "ROOM2",
    "ROOM3",
    "ROOM4",
)
NUMBERS = (*range(1, 11), *range(16, 31))
FIELDS = ("status", "action", "device", "room", "number")
NEGATIVE_REASONS = ("negation", "question", "multiple", "timing", "setting", "unknown", "clarify")

HEAD_SIZES = (
    len(STATUSES),
    len(ACTIONS) + 1,
    len(DEVICES) + 1,
    len(ROOMS) + 1,
    len(NUMBERS) + 1,
)

DEFAULT_CAPABILITIES: dict[str, dict] = {
    "LIGHT": {"actions": set(ACTIONS), "number_range": (1, 10)},
    "FAN": {"actions": set(ACTIONS), "number_range": (1, 10)},
    "AC": {"actions": set(ACTIONS), "number_range": (16, 30)},
    "TV": {"actions": set(ACTIONS), "number_range": (1, 10)},
    "BELL": {"actions": {"TURN_ON", "TURN_OFF"}, "number_range": None},
}


def canonical(
    status: str,
    action: str | None = None,
    device: str | None = None,
    room: str | None = None,
    number: int | None = None,
) -> dict:
    return dict(zip(FIELDS, (status, action, device, room, number)))


@dataclass(frozen=True)
class Validation:
    executable: bool
    reason: str


def load_installations(path: Path) -> dict[str, set[str]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: set(rooms) for name, rooms in doc["installed"].items()}


def load_capabilities(path: Path) -> dict[str, dict]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw = doc.get("capabilities")
    if not raw:
        return {dev: {"actions": set(cfg["actions"]), "number_range": cfg["number_range"]} for dev, cfg in DEFAULT_CAPABILITIES.items()}
    parsed: dict[str, dict] = {}
    for dev, cfg in raw.items():
        rng = cfg.get("number_range")
        parsed[dev] = {
            "actions": set(cfg["actions"]),
            "number_range": (int(rng[0]), int(rng[1])) if rng is not None else None,
        }
    return parsed


def is_valid_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in NUMBERS


def validate_record(
    record: object,
    installations: dict[str, set[str]],
    capabilities: dict[str, dict] | None = None,
) -> Validation:
    if not isinstance(record, dict) or set(record) != set(FIELDS):
        return Validation(False, "SCHEMA")
    status, action, device, room, number = (record[k] for k in FIELDS)
    if status not in STATUSES:
        return Validation(False, "STATUS")
    if status != "OK":
        if any(x is not None for x in (action, device, room, number)):
            return Validation(False, "NULL_RULE")
        return Validation(False, status)
    if action not in ACTIONS or device not in DEVICES or room not in ROOMS:
        return Validation(False, "ENUM_OR_NONE")
    if action == "SET":
        if not is_valid_number(number):
            return Validation(False, "NUMBER_RULE")
    elif number is not None:
        return Validation(False, "NUMBER_RULE")
    caps = capabilities if capabilities is not None else DEFAULT_CAPABILITIES
    dev_cap = caps.get(device)
    if dev_cap is None:
        return Validation(False, "UNSUPPORTED_CAPABILITY")
    if dev_cap is not None:
        if action not in dev_cap["actions"]:
            return Validation(False, "UNSUPPORTED_CAPABILITY")
        if action == "SET":
            rng = dev_cap.get("number_range")
            if rng is None or not (rng[0] <= number <= rng[1]):
                return Validation(False, "OUT_OF_RANGE")
    if room not in installations.get(device, set()):
        return Validation(False, "NOT_INSTALLED")
    return Validation(True, "EXECUTABLE")


def label_maps() -> dict[str, list[str]]:
    return {
        "status": list(STATUSES),
        "action": [*ACTIONS, "NONE"],
        "device": [*DEVICES, "NONE"],
        "room": [*ROOMS, "NONE"],
        "number": [*[str(n) for n in NUMBERS], "NONE"],
    }


def json_record(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))
