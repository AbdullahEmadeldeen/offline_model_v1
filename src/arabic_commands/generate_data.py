"""Deterministic synthetic v1.2 data generator; no file is generated until invoked."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .normalization import normalize
from .data_contract import DATA_VERSION, RESERVED_TRAIN_PAIRS, SETTABLE_DEVICES, number_surface, structural_id
from .schema import (
    ACTIONS,
    DEVICES,
    NEGATIVE_REASONS,
    NUMBERS,
    ROOMS,
    canonical,
    load_capabilities,
    load_installations,
    validate_record,
)

SPLITS = ("train", "val", "test")
ONOFF_ACTIONS = ("TURN_ON", "TURN_OFF")


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def families(root: Path) -> list[dict]:
    tmpl = _read_yaml(root / "data/definitions/templates.yaml")
    negative = _read_yaml(root / "data/definitions/negative_templates.yaml")
    result = [
        {"id": f"ok_{action}_{i:02d}", "kind": "OK", "action": action, "pattern": pattern}
        for action in ONOFF_ACTIONS
        for i, pattern in enumerate(tmpl["ok_patterns"])
    ]
    result.extend(
        {"id": f"set_SET_{i:02d}", "kind": "OK", "action": "SET", "pattern": pattern}
        for i, pattern in enumerate(tmpl["set_patterns"])
    )
    for action in ("INCREASE", "DECREASE"):
        result.extend(
            {"id": f"rel_{action}_{i:02d}", "kind": "OK", "action": action, "pattern": pattern}
            for i, pattern in enumerate(tmpl["relative_patterns"])
        )
    for reason in NEGATIVE_REASONS:
        patterns = negative[reason]
        for i, pattern in enumerate(patterns):
            result.append(
                {
                    "id": f"{reason}_{i:02d}",
                    "kind": reason,
                    "action": ONOFF_ACTIONS[i % 2],
                    "pattern": pattern,
                }
            )
    for item in result:
        item["structural_family"] = structural_id(item["kind"], item["pattern"])
    return result


def assign_families(items: list[dict], seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    result = {split: [] for split in SPLITS}
    groups = defaultdict(lambda: defaultdict(list))
    for item in items:
        # Allocate whole structures across actions, not each action independently.
        groups[item["kind"]][item["structural_family"]].append(item)
    for kind, structures in groups.items():
        keys = sorted(structures)
        rng.shuffle(keys)
        n = len(keys)
        val_n = max(3, round(n * 0.15))
        test_n = max(3, round(n * 0.15))
        if n - val_n - test_n < 3:
            raise ValueError(f"{kind}: need >=9 distinct structural families, got {n}")
        buckets = [keys[:n-val_n-test_n], keys[n-val_n-test_n:n-test_n], keys[n-test_n:]]
        if kind == "OK":
            # Joint allocation preserves cross-action siblings while guaranteeing
            # three distinct structures for EACH action in EACH split.
            for attempt in range(10000):
                if all(sum(any(f["action"] == action for f in structures[key]) for key in bucket) >= 3
                       for bucket in buckets for action in ACTIONS):
                    break
                rng.shuffle(keys)
                buckets = [keys[:n-val_n-test_n], keys[n-val_n-test_n:n-test_n], keys[n-test_n:]]
            else:
                raise ValueError("Cannot allocate three structural families per action/split; add templates")
        if kind == "setting":
            is_invalid = lambda key: any("{invalid_number}" in item["pattern"] for item in structures[key])
            for target_index in range(3):
                if not any(is_invalid(k) for k in buckets[target_index]):
                    donor_index = next(i for i in range(3) if sum(is_invalid(k) for k in buckets[i]) > 1)
                    incoming = next(k for k in buckets[donor_index] if is_invalid(k))
                    outgoing = next(k for k in buckets[target_index] if not is_invalid(k))
                    buckets[donor_index].remove(incoming); buckets[target_index].remove(outgoing)
                    buckets[donor_index].append(outgoing); buckets[target_index].append(incoming)
        for split, selected in zip(SPLITS, buckets):
            for key in selected:
                result[split].extend(structures[key])
    return result


def _render(
    family: dict,
    lex: dict,
    rng: random.Random,
    device: str,
    room: str,
    number: int | None = None,
) -> str:
    action = family["action"]
    onoff_a = rng.choice(ONOFF_ACTIONS)
    onoff_b = ONOFF_ACTIONS[1] if onoff_a == ONOFF_ACTIONS[0] else ONOFF_ACTIONS[0]
    set_dev = family.get("invalid_device") or (device if device in SETTABLE_DEVICES else rng.choice(SETTABLE_DEVICES))
    num_val = number if number is not None else rng.choice(lex["numbers"][set_dev])
    pattern = family["pattern"]
    device_text = rng.choice(lex["devices"][device])
    feminine = normalize(device_text) in {normalize(x) for x in lex["feminine_devices"]}
    # Use coherent device-specific verbs and gender, including attached pronouns.
    verb_choices = lex["verbs"][action]
    if device != "LIGHT" and action == "TURN_ON":
        verb_choices = [v for v in verb_choices if v != "ولع"]
    intransitive = (
        ("تشتغل" if feminine else "يشتغل") if action == "TURN_ON"
        else ("تطفي" if feminine else "يطفي")
    )
    obj_verb = (
        rng.choice(["شغلها", "افتحها"] if feminine else ["شغله", "افتحه"])
        if action == "TURN_ON" else
        rng.choice(["طفيها", "اقفلها"] if feminine else ["طفيه", "اقفله"])
    )
    if action in ("INCREASE", "DECREASE") and device == "AC":
        # Explicitly request temperature; bare "علي التكييف" is ambiguous.
        level_word = "درجة حرارة"
        pattern = pattern.replace("{level_word} {device}", "{device}").replace("{device}", "{level_word} {device}")
    elif device == "TV" and action in ("SET", "INCREASE", "DECREASE"):
        level_word = "صوت"
        pattern = pattern.replace("{level_word} {device}", "{device}").replace("{device}", "{level_word} {device}")
    else:
        level_word = rng.choice(lex["level_words"][device])
    replacements = {
        "verb": rng.choice(verb_choices),
        "t_verb": rng.choice([v for v in lex["t_verbs"][action] if device == "LIGHT" or v != "تولع"]),
        "li_verb": rng.choice([v for v in lex["li_verbs"][action] if device == "LIGHT" or v != "ولعلي"]),
        "intransitive": intransitive,
        "verb_obj": obj_verb,
        "verb_onoff": rng.choice(lex["verbs"][onoff_a]),
        "verb_onoff2": rng.choice(lex["verbs"][onoff_b]),
        "t_verb_onoff": rng.choice(lex["t_verbs"][onoff_a]),
        "t_verb_onoff2": rng.choice(lex["t_verbs"][onoff_b]),
        "device": device_text,
        "device2": rng.choice(lex["devices"][rng.choice(DEVICES)]),
        "settable_device": rng.choice(lex["devices"][set_dev]),
        "unknown_device": rng.choice(lex["unknown_devices"]),
        "room": rng.choice(lex["rooms"][room]),
        "room2": rng.choice(lex["rooms"][rng.choice(ROOMS)]),
        "unknown_room": rng.choice(lex["unknown_rooms"]),
        "level_word": level_word,
        "number": number_surface(num_val, rng, family.get("number_style")),
        "invalid_number": number_surface(family.get("invalid_value", 99), rng, family.get("invalid_style")),
        "neg_verb": rng.choice(lex["negative_verbs"]),
        "neg_request": rng.choice(lex["negative_requests"]),
        "feminine_suffix": "ة" if feminine else "",
        "object_pronoun": "ها" if feminine else "ه",
        "polite": rng.choice(lex["polite"]),
        "polite_t": rng.choice(lex["polite_t"]),
        "connector": rng.choice(lex["connectors"]),
    }
    # Apply discourse prefixes symmetrically so they cannot serve as a negative-only shortcut.
    if rng.random() < 0.20:
        pattern = rng.choice(["يا مساعد ", "بص ", "اسمع "]) + pattern
    rendered = " ".join(pattern.format(**replacements).split())
    # Agreement applies to the first device; room names retain their own spelling.
    if feminine:
        rendered = rendered.replace(device_text + " بتاع ", device_text + " بتاعة ")
    else:
        rendered = rendered.replace(device_text + " بتاعة ", device_text + " بتاع ")
    return rendered


def _noise(text: str, rng: random.Random) -> str:
    # Perturbations that survive arabic-light-v1 normalization and reflect Egyptian STT variants.
    recipes = [
        lambda x: x.replace("ة", "ه"),
        lambda x: x.replace("ة", "ه", 1),
        lambda x: x.replace(" في ", " ف ", 1),
        lambda x: x.replace(" في ال", " فال", 1),
        lambda x: x.replace("تكييف", "تكيف"),
        lambda x: x.replace("تيليفزيون", "تليفزيون"),
        lambda x: x.replace("يا ريت", "ياريت"),
        lambda x: re.sub(r"ي\b", "ى", x),
        lambda x: x.replace("اقفل", "قفل", 1),
        lambda x: x.replace("أوضة", "اوضه", 1),
    ]
    noisy = rng.choice(recipes)(text)
    if rng.random() < 0.35:
        noisy = noisy.replace("ة", "ه")
    return noisy


def _target(family: dict, device: str, room: str, number: int | None) -> dict:
    if family["kind"] == "OK":
        return canonical("OK", family["action"], device, room, number if family["action"] == "SET" else None)
    return canonical("CLARIFY" if family["kind"] == "clarify" else "UNSUPPORTED")


def generate(root: Path, cfg: dict) -> dict:
    lex = _read_yaml(root / "data/definitions/lexicon.yaml")
    devices_path = root / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    rng = random.Random(cfg["seed"])
    allocated = assign_families(families(root), cfg["seed"])
    count = cfg["count"]
    split_sizes = {
        "train": round(count * cfg["split_fractions"]["train"]),
        "val": round(count * cfg["split_fractions"]["val"]),
    }
    split_sizes["test"] = count - sum(split_sizes.values())
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    challenge_texts = set()
    for path in sorted((root / "data/challenge").glob("*.jsonl")):
        if path.exists():
            challenge_texts.update(
                normalize(json.loads(line)["text"])
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    seen: dict[str, dict] = {}

    for split in SPLITS:
        onoff_pairs = [
            (device, room)
            for device in DEVICES
            for room in ROOMS
            if split != "train" or (device, room) not in RESERVED_TRAIN_PAIRS
        ]
        settable_pairs = [
            (device, room)
            for device in SETTABLE_DEVICES
            for room in ROOMS
            if split != "train" or (device, room) not in RESERVED_TRAIN_PAIRS
        ]
        # Every device/value is supervised in digits AND words, not just globally.
        required_numbers = [(dev, int(n), style) for dev in SETTABLE_DEVICES
                            for n in lex["numbers"][dev] for style in ("digits", "words")]
        rng.shuffle(required_numbers)
        if not cfg.get("require_pair_coverage", True):
            onoff_pairs = [(d, next(r for r in ROOMS if (d, r) in onoff_pairs)) for d in DEVICES]
            settable_pairs = [(d, next(r for r in ROOMS if (d, r) in settable_pairs)) for d in SETTABLE_DEVICES]

        group = allocated[split]
        negatives = [f for f in group if f["kind"] != "OK"]
        positives = [f for f in group if f["kind"] == "OK"]
        pos_by_action = defaultdict(list)
        for f in positives:
            pos_by_action[f["action"]].append(f)

        desired_negative = round(split_sizes[split] * cfg["negative_fraction"])
        desired_positive = split_sizes[split] - desired_negative
        if desired_negative < len(negatives) or desired_positive < len(positives):
            raise ValueError(f"Count {split_sizes[split]} in {split} cannot cover all families at requested fraction")

        plan = list(positives) + list(negatives)
        required_by_action = {
            "TURN_ON": len(onoff_pairs), "TURN_OFF": len(onoff_pairs),
            "SET": len(required_numbers) + len(settable_pairs),
            "INCREASE": len(settable_pairs), "DECREASE": len(settable_pairs),
        }
        remaining_pos = desired_positive - len(positives)
        for act, minimum in required_by_action.items():
            extra = max(0, minimum - len(pos_by_action[act]))
            if extra > remaining_pos:
                raise ValueError(f"Positive budget too small for {split} coverage; increase count")
            plan.extend(rng.choice(pos_by_action[act]) for _ in range(extra))
            remaining_pos -= extra
        action_weights = {"TURN_ON": 1.0, "TURN_OFF": 1.0, "SET": 1.8, "INCREASE": 1.1, "DECREASE": 1.1}
        chosen_actions = rng.choices(ACTIONS, weights=[action_weights[a] for a in ACTIONS], k=remaining_pos)
        for act in chosen_actions:
            plan.append(rng.choice(pos_by_action[act]))

        invalid_cases = [(dev, value, style) for dev in SETTABLE_DEVICES
                         for value in ([0, 15, 31, 99] if dev == "AC" else [0, 11, 31, 99])
                         for style in ("digits", "words")]
        invalid_families = [f for f in negatives if "{invalid_number}" in f["pattern"]]
        extra_invalid = max(0, len(invalid_cases) - len(invalid_families))
        plan.extend(rng.choice(invalid_families) for _ in range(extra_invalid))
        remaining_neg = desired_negative - len(negatives) - extra_invalid
        if remaining_neg < 0:
            raise ValueError(f"Negative budget too small for invalid-number coverage in {split}")
        neg_by_kind = {reason: [f for f in negatives if f["kind"] == reason] for reason in NEGATIVE_REASONS}
        for reason, choices in neg_by_kind.items():
            extra = max(0, cfg["min_negative_per_subtype"] - len(choices) - (extra_invalid if reason == "setting" else 0))
            if extra > remaining_neg:
                raise ValueError(f"Negative budget too small in {split}")
            plan.extend(rng.choice(choices) for _ in range(extra))
            remaining_neg -= extra
        reasons = list(NEGATIVE_REASONS)
        for i in range(remaining_neg):
            plan.append(rng.choice(neg_by_kind[reasons[i % len(reasons)]]))
        rng.shuffle(plan)

        onoff_idx = Counter()
        set_pair_idx = 0
        rel_pair_idx = Counter()
        num_idx = 0
        invalid_idx = 0

        for family in plan:
            created = None
            action = family["action"]
            for _ in range(cfg["max_attempts_per_example"]):
                number: int | None = None
                number_style = None
                if family["kind"] == "OK":
                    if action == "SET":
                        if num_idx < len(required_numbers):
                            device, number, number_style = required_numbers[num_idx]
                            room = rng.choice([r for r in ROOMS if split != "train" or (device, r) not in RESERVED_TRAIN_PAIRS])
                        elif set_pair_idx < len(settable_pairs):
                            device, room = settable_pairs[set_pair_idx]
                            number = int(rng.choice(lex["numbers"][device]))
                        else:
                            device, number, number_style = rng.choice(required_numbers)
                            room = rng.choice(ROOMS)
                    elif action in ("INCREASE", "DECREASE"):
                        if rel_pair_idx[action] < len(settable_pairs):
                            device, room = settable_pairs[rel_pair_idx[action]]
                        else:
                            device = rng.choice(SETTABLE_DEVICES)
                            room = rng.choice(ROOMS)
                    else:
                        if onoff_idx[action] < len(onoff_pairs):
                            device, room = onoff_pairs[onoff_idx[action]]
                        else:
                            device, room = rng.choice(DEVICES), rng.choice(ROOMS)
                else:
                    device, room = rng.choice(DEVICES), rng.choice(ROOMS)

                if split == "train" and (device, room) in RESERVED_TRAIN_PAIRS:
                    continue

                if family["kind"] == "OK" and action == "SET" and number_style is None:
                    number_style = rng.choice(("digits", "words"))
                invalid_setting = None
                render_family = {**family, "number_style": number_style}
                if "{invalid_number}" in family["pattern"]:
                    invalid_device, invalid_value, invalid_style = invalid_cases[invalid_idx % len(invalid_cases)]
                    invalid_setting = {"device": invalid_device, "value": invalid_value, "style": invalid_style}
                    render_family.update(invalid_device=invalid_device, invalid_value=invalid_value, invalid_style=invalid_style)
                text = _render(render_family, lex, rng, device, room, number)
                if split == "train" and rng.random() < 0.30:
                    text = _noise(text, rng)
                normalized = normalize(text)
                target = _target(family, device, room, number)
                if normalized in challenge_texts:
                    continue
                if normalized in seen:
                    if seen[normalized] != target:
                        raise ValueError(f"Contradictory normalized label: {normalized} -> {seen[normalized]} vs {target}")
                    continue
                seen[normalized] = target

                if family["kind"] == "OK":
                    if action == "SET":
                        if num_idx < len(required_numbers):
                            num_idx += 1
                        elif set_pair_idx < len(settable_pairs):
                            set_pair_idx += 1
                    elif action in ("INCREASE", "DECREASE"):
                        rel_pair_idx[action] += 1
                    else:
                        onoff_idx[action] += 1

                if invalid_setting is not None:
                    invalid_idx += 1
                verdict = validate_record(target, installations, capabilities)
                installed = bool(target["status"] == "OK" and room in installations[device])
                created = {
                    "id": hashlib.sha256(f"{split}|{normalized}".encode()).hexdigest()[:16],
                    "text": text,
                    "normalized_text": normalized,
                    "target": target,
                    "template_family": family["id"],
                    "structural_family": family["structural_family"],
                    "number_style": number_style if action == "SET" and family["kind"] == "OK" else None,
                    "invalid_setting": invalid_setting,
                    "source": "synthetic",
                    "reason": None if family["kind"] == "OK" else family["kind"],
                    "split": split,
                    "metadata": {
                        "installed": installed,
                        "expected_executable": verdict.executable,
                    },
                }
                break
            if created is None:
                raise ValueError(
                    f"Could not generate {split}/{family['id']} uniquely after {cfg['max_attempts_per_example']} attempts; reduce count or add patterns"
                )
            rows[split].append(created)

    # Validate in memory before touching the active dataset.
    from .validate_data import validate_rows
    validate_rows(rows, cfg, installations, capabilities)
    from .provenance import archive_active_data
    archive_active_data(root)
    out = root / "data/generated"
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split in SPLITS:
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[split]), encoding="utf-8")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()

    with (out / "preview.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "split", "text", "status", "action", "device", "room", "number", "reason", "executable"])
        for split in SPLITS:
            for row in rows[split][:50]:
                writer.writerow(
                    [
                        row["id"],
                        split,
                        row["text"],
                        *(row["target"][k] for k in ("status", "action", "device", "room", "number")),
                        row["reason"],
                        row["metadata"]["expected_executable"],
                    ]
                )

    manifest = {
        "version": DATA_VERSION,
        "config": cfg,
        "sources_sha256": {
            str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [root / "data/definitions/lexicon.yaml", root / "data/definitions/templates.yaml",
                         root / "data/definitions/negative_templates.yaml", root / "configs/devices.yaml",
                         root / "src/arabic_commands/generate_data.py", root / "src/arabic_commands/data_contract.py"]
            if path.exists()
        },
        "generator_seed": cfg["seed"],
        "count": count,
        "sha256": hashes,
        "vocabulary": {
            split: {"unique_normalized_words": len({w for row in group for w in row["normalized_text"].split()}),
                    "word_occurrences": sum(len(row["normalized_text"].split()) for row in group),
                    "structural_families": len({row["structural_family"] for row in group})}
            for split, group in rows.items()
        },
        "distributions": {
            split: {
                "status": dict(Counter(r["target"]["status"] for r in rows[split])),
                "action": dict(Counter(r["target"]["action"] for r in rows[split])),
                "reason": dict(Counter(r["reason"] for r in rows[split])),
            }
            for split in SPLITS
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
