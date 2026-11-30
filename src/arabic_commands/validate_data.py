"""Frozen split, label table, coverage, and challenge-data checks."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .datasets import read_jsonl
from .normalization import normalize
from .schema import ACTIONS, DEVICES, ROOMS, NEGATIVE_REASONS, load_installations, validate_record


def validate_rows(rows_by_split: dict[str, list[dict]], cfg: dict, installations: dict) -> None:
    texts, families, ids = {}, {}, set()
    ok_families = set()
    for split, rows in rows_by_split.items():
        status_families = defaultdict(set)
        devices, rooms = set(), set()
        reasons = Counter()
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
            target, reason = row["target"], row["reason"]
            verdict = validate_record(target, installations)
            if target["status"] == "OK":
                if reason is not None:
                    raise ValueError("OK row has negative reason")
                ok_families.add(family)
                status_families[target["action"]].add(family)
                devices.add(target["device"])
                rooms.add(target["room"])
                expected = verdict.executable
            else:
                if reason not in NEGATIVE_REASONS or target["status"] != ("CLARIFY" if reason == "clarify" else "UNSUPPORTED"):
                    raise ValueError("Negative row violates priority label table")
                status_families[reason].add(family)
                reasons[reason] += 1
                expected = False
            if row["metadata"] != {"installed": expected, "expected_executable": expected}:
                raise ValueError("Manifest metadata mismatch")
        if devices != set(DEVICES) or rooms != set(ROOMS):
            raise ValueError(f"Missing device or room coverage in {split}")
        for action in ACTIONS:
            if len(status_families[action]) < cfg["min_ok_families_per_action_split"]:
                raise ValueError(f"Insufficient {action} families in {split}")
        for reason in NEGATIVE_REASONS:
            if len(status_families[reason]) < cfg["min_negative_families_per_subtype_split"] or reasons[reason] < cfg["min_negative_per_subtype"]:
                raise ValueError(f"Insufficient {reason} coverage in {split}")
    if len(ok_families) < cfg["min_ok_families_total"]:
        raise ValueError("Insufficient OK families overall")


def validate_generated(root: Path, cfg: dict) -> None:
    rows = {split: read_jsonl(root / "data/generated" / f"{split}.jsonl") for split in ("train", "val", "test")}
    validate_rows(rows, cfg, load_installations(root / "configs/devices.yaml"))


def validate_challenge(root: Path) -> None:
    installations = load_installations(root / "configs/devices.yaml")
    generated = set()
    train_pairs = set()
    for split in ("train", "val", "test"):
        path = root / "data/generated" / f"{split}.jsonl"
        if path.exists():
            split_rows = read_jsonl(path)
            generated.update(row["normalized_text"] for row in split_rows)
            if split == "train":
                train_pairs = {(row["target"]["device"], row["target"]["room"])
                               for row in split_rows if row["target"]["status"] == "OK"}
    counts = Counter()
    seen = set()
    seen_texts = set()
    for name in ("dev_challenge", "final_challenge"):
        for row in read_jsonl(root / "data/challenge" / f"{name}.jsonl"):
            normalized = normalize(row["text"])
            if row["id"] in seen or normalized in seen_texts or normalized in generated:
                raise ValueError("Challenge duplicate or generated-data leakage")
            seen.add(row["id"])
            seen_texts.add(normalized)
            category = row["category"]
            counts[category] += 1
            target = row["target"]
            verdict = validate_record(target, installations)
            if target["status"] == "OK" and verdict.reason not in ("EXECUTABLE", "NOT_INSTALLED"):
                raise ValueError("Invalid challenge OK target")
            if target["status"] != "OK" and (target["action"], target["device"], target["room"]) != (None, None, None):
                raise ValueError("Challenge null rule")
            if row["source"] != "Codex-authored; pending human review":
                raise ValueError("Challenge provenance missing")
            if category == "held_out_combination":
                pair = target["device"], target["room"]
                if pair not in {("FAN", "BEDROOM"), ("AC", "LIVING_ROOM")} or not verdict.executable:
                    raise ValueError("Challenge held-out pair is wrong or not installed")
                if pair in train_pairs:
                    raise ValueError("Held-out combination leaked into training")
    for category in ("independent", "held_out_combination", "stt_noise", "ambiguous_negative"):
        if counts[category] < 30:
            raise ValueError(f"Challenge category {category}: {counts[category]} < 30")
