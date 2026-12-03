"""Frozen split, label table, coverage, and challenge-data checks."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import json
import hashlib

from .data_contract import DATA_VERSION, RESERVED_TRAIN_PAIRS, NUMBER_WORDS
from .normalization import normalize

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

from .normalization import normalize
from .schema import (
    ACTIONS,
    DEFAULT_CAPABILITIES,
    DEVICES,
    NEGATIVE_REASONS,
    NUMBERS,
    ROOMS,
    load_capabilities,
    load_installations,
    validate_record,
)




def validate_rows(
    rows_by_split: dict[str, list[dict]],
    cfg: dict,
    installations: dict,
    capabilities: dict | None = None,
) -> None:
    capabilities = capabilities if capabilities is not None else DEFAULT_CAPABILITIES
    texts, families, ids = {}, {}, set()
    ok_families = set()
    structures = {}
    for split, rows in rows_by_split.items():
        status_families = defaultdict(set)
        actions, devices, rooms, numbers = set(), set(), set(), set()
        reasons = Counter()
        pairs = set()
        value_styles = set()
        invalid_coverage = set()
        if len(rows) != (round(cfg["count"] * cfg["split_fractions"][split]) if split != "test" else cfg["count"] - round(cfg["count"] * cfg["split_fractions"]["train"]) - round(cfg["count"] * cfg["split_fractions"]["val"])):
            raise ValueError(f"Wrong row count in {split}")
        for row in rows:
            if row["split"] != split or row["id"] in ids:
                raise ValueError(f"Wrong split or duplicate ID: {row['id']}")
            ids.add(row["id"])
            norm = normalize(row["text"])
            if norm != row["normalized_text"] or norm in texts:
                raise ValueError(f"Normalization mismatch or duplicate: {norm}")
            texts[norm] = (split, row["target"])
            family = row["template_family"]
            if family in families and families[family] != split:
                raise ValueError(f"Family leakage: {family}")
            families[family] = split
            structure = row["structural_family"]
            if structures.setdefault(structure, split) != split:
                raise ValueError(f"Structural family leakage: {structure}")
            target, reason = row["target"], row["reason"]
            verdict = validate_record(target, installations, capabilities)
            if verdict.reason not in ("EXECUTABLE", "NOT_INSTALLED", "CLARIFY", "UNSUPPORTED"):
                raise ValueError(f"Invalid target on {row['id']}: {verdict.reason}")
            if target["status"] == "OK":
                if reason is not None:
                    raise ValueError("OK row has negative reason")
                pair = (target["device"], target["room"])
                if split == "train" and pair in RESERVED_TRAIN_PAIRS:
                    raise ValueError("Held-out pair leaked into training")
                pairs.add((target["action"], *pair))
                if target["action"] == "SET":
                    style = row["number_style"]
                    value_styles.add((target["device"], target["number"], style))
                    candidates = NUMBER_WORDS[target["number"]] if style == "words" else [str(target["number"])]
                    padded = " " + norm + " "
                    if not any(" " + normalize(x).replace("ة", "ه").replace("ي", "ى") + " " in padded.replace("ة", "ه").replace("ي", "ى") for x in candidates):
                        raise ValueError(f"SET number absent from text: {row}")
                ok_families.add(family)
                status_families[target["action"]].add(family)
                actions.add(target["action"])
                devices.add(target["device"])
                rooms.add(target["room"])
                if target["number"] is not None:
                    numbers.add(target["number"])
                expected_installed = target["room"] in installations.get(target["device"], set())
                expected_exec = verdict.executable
            else:
                if reason not in NEGATIVE_REASONS or target["status"] != ("CLARIFY" if reason == "clarify" else "UNSUPPORTED"):
                    raise ValueError("Negative row violates priority label table")
                status_families[reason].add(family)
                reasons[reason] += 1
                invalid = row.get("invalid_setting")
                if invalid:
                    invalid_coverage.add((invalid["device"], invalid["value"], invalid["style"]))
                    cap = capabilities[invalid["device"]]["number_range"]
                    if cap[0] <= invalid["value"] <= cap[1]:
                        raise ValueError("Invalid-number example contains a supported value")
                    candidates = NUMBER_WORDS[invalid["value"]] if invalid["style"] == "words" else [str(invalid["value"])]
                    if not any(" " + normalize(x).replace("ة", "ه").replace("ي", "ى") + " " in (" " + norm + " ").replace("ة", "ه").replace("ي", "ى") for x in candidates):
                        raise ValueError("Invalid-number value absent from text")
                expected_installed = False
                expected_exec = False
            if row["metadata"] != {"installed": expected_installed, "expected_executable": expected_exec}:
                raise ValueError("Manifest metadata mismatch")
        negatives = sum(reasons.values())
        if negatives != round(len(rows) * cfg["negative_fraction"]):
            raise ValueError(f"Wrong negative fraction in {split}")
        for dev, cap in capabilities.items():
            for action in cap["actions"]:
                expected_rooms = [room for room in ROOMS if split != "train" or (dev, room) not in RESERVED_TRAIN_PAIRS]
                observed = {room for act, device, room in pairs if act == action and device == dev}
                if not observed or (cfg.get("require_pair_coverage", True) and observed != set(expected_rooms)):
                    raise ValueError(f"Incomplete pair coverage {split}/{action}/{dev}")
            if cap["number_range"]:
                lo, hi = cap["number_range"]
                for number in range(lo, hi + 1):
                    for style in ("digits", "words"):
                        if (dev, number, style) not in value_styles:
                            raise ValueError(f"Missing device/value/style {split}/{dev}/{number}/{style}")
                for value in ([0, 15, 31, 99] if dev == "AC" else [0, 11, 31, 99]):
                    for style in ("digits", "words"):
                        if (dev, value, style) not in invalid_coverage:
                            raise ValueError(f"Missing invalid boundary {split}/{dev}/{value}/{style}")
        if actions != set(ACTIONS) or devices != set(DEVICES) or rooms != set(ROOMS) or numbers != set(NUMBERS):
            raise ValueError(f"Incomplete action/device/room/number coverage in {split}")
        for action in ACTIONS:
            if len(status_families[action]) < cfg["min_ok_families_per_action_split"]:
                raise ValueError(f"Insufficient {action} families in {split}")
        for reason in NEGATIVE_REASONS:
            if len(status_families[reason]) < cfg["min_negative_families_per_subtype_split"] or reasons[reason] < cfg["min_negative_per_subtype"]:
                raise ValueError(f"Insufficient {reason} coverage in {split}")
    if len(ok_families) < cfg["min_ok_families_total"]:
        raise ValueError("Insufficient OK families overall")


def validate_generated(root: Path, cfg: dict) -> None:
    validate_definitions(root)
    devices_path = root / "configs/devices.yaml"
    from .generate_data import families, assign_families
    definitions = {f["id"]: f for f in families(root)}
    allocation = {f["id"]: split for split, group in assign_families(list(definitions.values()), cfg["seed"]).items() for f in group}
    rows = {split: read_jsonl(root / "data/generated" / f"{split}.jsonl") for split in ("train", "val", "test")}
    for split, group in rows.items():
        for row in group:
            family = definitions.get(row["template_family"])
            if family is None or allocation[family["id"]] != split or family["structural_family"] != row["structural_family"]:
                raise ValueError("Unknown or misallocated structural family")
            if family["kind"] == "OK":
                if row["target"]["status"] != "OK" or row["target"]["action"] != family["action"]:
                    raise ValueError("Target conflicts with template action")
            elif row["reason"] != family["kind"]:
                raise ValueError("Target reason conflicts with negative template")
    validate_rows(rows, cfg, load_installations(devices_path), load_capabilities(devices_path))
    manifest = json.loads((root / "data/generated/manifest.json").read_text(encoding="utf-8"))
    for split, expected in manifest["sha256"].items():
        if hashlib.sha256((root / "data/generated" / f"{split}.jsonl").read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dataset hash mismatch: {split}")
    for filename, expected in manifest.get("sources_sha256", {}).items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Generator source changed: {filename}; regenerate dataset")


def validate_definitions(root: Path) -> None:
    import yaml
    lex = yaml.safe_load((root / "data/definitions/lexicon.yaml").read_text(encoding="utf-8"))
    caps = load_capabilities(root / "configs/devices.yaml")
    installations = load_installations(root / "configs/devices.yaml")
    if set(caps) != set(DEVICES) or set(installations) != set(DEVICES):
        raise ValueError("Device definitions differ from the schema")
    for section, expected in (("devices", DEVICES), ("rooms", ROOMS)):
        if set(lex[section]) != set(expected):
            raise ValueError(f"Incomplete {section} aliases")
        owners = {}
        for label, aliases in lex[section].items():
            for alias in aliases:
                key = normalize(alias)
                if not key or owners.setdefault(key, label) != label:
                    raise ValueError(f"Conflicting {section} alias: {alias}")
        other = lex["unknown_devices"] if section == "devices" else lex["unknown_rooms"] + lex["generic_rooms"]
        if set(owners) & {normalize(alias) for alias in other}:
            raise ValueError(f"Known and unknown/generic {section} aliases overlap")
    for dev, cap in caps.items():
        if not cap["actions"] <= set(ACTIONS) or not installations[dev] <= set(ROOMS):
            raise ValueError(f"Invalid capability/installation enum: {dev}")
        if cap["number_range"]:
            low, high = cap["number_range"]
            if set(lex["numbers"].get(dev, [])) != set(range(low, high + 1)):
                raise ValueError(f"Lexicon/capability number mismatch: {dev}")
            if not set(range(low, high + 1)) <= set(NUMBERS):
                raise ValueError(f"Numeric labels cannot represent {dev} values")


def validate_challenge(root: Path) -> None:
    devices_path = root / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    generated = set()
    train_pairs = set()
    for split in ("train", "val", "test"):
        path = root / "data/generated" / f"{split}.jsonl"
        if path.exists():
            split_rows = read_jsonl(path)
            generated.update(row["normalized_text"] for row in split_rows)
            if split == "train":
                train_pairs = {
                    (row["target"]["device"], row["target"]["room"])
                    for row in split_rows
                    if row["target"]["status"] == "OK"
                }
    counts = Counter()
    seen = set()
    seen_texts = set()
    for path in sorted((root / "data/challenge").glob("*.jsonl")):
        for row in read_jsonl(path):
            normalized = normalize(row["text"])
            if row["id"] in seen or normalized in seen_texts or normalized in generated:
                raise ValueError(f"Challenge duplicate or generated-data leakage: {row['id']}")
            seen.add(row["id"])
            seen_texts.add(normalized)
            category = row["category"]
            counts[category] += 1
            target = row["target"]
            verdict = validate_record(target, installations, capabilities)
            if verdict.reason not in ("EXECUTABLE", "NOT_INSTALLED", "CLARIFY", "UNSUPPORTED"):
                raise ValueError(f"Invalid challenge target on {row['id']}: {verdict.reason}")
            if target["status"] == "OK" and verdict.reason not in ("EXECUTABLE", "NOT_INSTALLED"):
                raise ValueError(f"Invalid challenge OK target on {row['id']}: {verdict.reason}")
            if target["status"] != "OK" and (
                target["action"],
                target["device"],
                target["room"],
                target["number"],
            ) != (None, None, None, None):
                raise ValueError(f"Challenge null rule failed on {row['id']}")
            if row.get("source") not in ("Codex-authored; pending human review", "human-authored"):
                raise ValueError("Challenge provenance missing")
            if category == "held_out_combination":
                pair = target["device"], target["room"]
                if pair not in RESERVED_TRAIN_PAIRS or not verdict.executable:
                    raise ValueError(f"Challenge held-out pair is wrong or not installed: {pair}")
                if pair in train_pairs:
                    raise ValueError("Held-out combination leaked into training")
    for category in ("independent", "held_out_combination", "stt_noise", "ambiguous_negative"):
        if counts[category] < 30:
            raise ValueError(f"Challenge category {category}: {counts[category]} < 30")
