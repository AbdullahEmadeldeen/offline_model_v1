"""Canonical records and mock installation validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

STATUSES = ("OK", "CLARIFY", "UNSUPPORTED")
ACTIONS = ("TURN_ON", "TURN_OFF")
DEVICES = ("LIGHT", "FAN", "AC")
ROOMS = ("LIVING_ROOM", "BEDROOM", "KIDS_ROOM", "KITCHEN", "BATHROOM")
FIELDS = ("status", "action", "device", "room")
NEGATIVE_REASONS = ("negation", "question", "multiple", "timing", "setting", "unknown", "clarify")


def canonical(status: str, action: str | None = None, device: str | None = None,
              room: str | None = None) -> dict:
    return dict(zip(FIELDS, (status, action, device, room)))


@dataclass(frozen=True)
class Validation:
    executable: bool
    reason: str


def load_installations(path: Path) -> dict[str, set[str]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: set(rooms) for name, rooms in doc["installed"].items()}


def validate_record(record: object, installations: dict[str, set[str]]) -> Validation:
    if not isinstance(record, dict) or set(record) != set(FIELDS):
        return Validation(False, "SCHEMA")
    status, action, device, room = (record[k] for k in FIELDS)
    if status not in STATUSES:
        return Validation(False, "STATUS")
    if status != "OK":
        if any(x is not None for x in (action, device, room)):
            return Validation(False, "NULL_RULE")
        return Validation(False, status)
    if action not in ACTIONS or device not in DEVICES or room not in ROOMS:
        return Validation(False, "ENUM_OR_NONE")
    if room not in installations.get(device, set()):
        return Validation(False, "NOT_INSTALLED")
    return Validation(True, "EXECUTABLE")


def json_record(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))
