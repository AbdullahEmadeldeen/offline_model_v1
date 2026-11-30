"""Deterministic synthetic pilot data; no file is generated until invoked by the user."""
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
from .schema import ACTIONS, DEVICES, ROOMS, NEGATIVE_REASONS, canonical, load_installations, validate_record

SPLITS = ("train", "val", "test")


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def families(root: Path) -> list[dict]:
    ok = _read_yaml(root / "data/definitions/templates.yaml")["ok_patterns"]
    negative = _read_yaml(root / "data/definitions/negative_templates.yaml")
    result = [{"id": f"ok_{action}_{i:02d}", "kind": "OK", "action": action, "pattern": pattern}
              for action in ACTIONS for i, pattern in enumerate(ok)]
    # Sixteen independent family IDs per subtype (10 train, 3 val, 3 test).
    for reason in NEGATIVE_REASONS:
        patterns = negative[reason]
        for i in range(16):
            result.append({"id": f"{reason}_{i:02d}", "kind": reason,
                           "action": ACTIONS[i % 2], "pattern": patterns[i % len(patterns)],
                           "variant": i // len(patterns)})
    return result


def assign_families(items: list[dict], seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    result = {split: [] for split in SPLITS}
    groups = defaultdict(list)
    for item in items:
        groups[(item["kind"], item["action"] if item["kind"] == "OK" else "negative")].append(item)
    for group in groups.values():
        rng.shuffle(group)
        n = len(group)
        if group[0]["kind"] != "OK":
            val_n = max(3, round(n * .15))
            test_n = max(3, round(n * .15))
            counts = (n - val_n - test_n, val_n)
        else:
            counts = (round(n * .70), round(n * .15))
        for split, slice_ in zip(SPLITS, (group[:counts[0]], group[counts[0]:sum(counts)], group[sum(counts):])):
            result[split].extend(slice_)
    return result


def _render(family: dict, lex: dict, rng: random.Random, device: str, room: str) -> str:
    action = family["action"]
    other_action = ACTIONS[1] if action == ACTIONS[0] else ACTIONS[0]
    pattern = family["pattern"]
    replacements = {
        "verb": rng.choice(lex["verbs"][action]),
        "t_verb": rng.choice(lex["t_verbs"][action]),
        "li_verb": rng.choice(lex["li_verbs"][action]),
        "intransitive": rng.choice(lex["intransitive"][action]),
        "verb_obj": rng.choice(lex["verb_obj"][action]),
        "verb2": rng.choice(lex["verbs"][other_action]),
        "t_verb2": rng.choice(lex["t_verbs"][other_action]),
        "device": rng.choice(lex["devices"][device]),
        "device2": rng.choice(lex["devices"][rng.choice(DEVICES)]),
        "room": rng.choice(lex["rooms"][room]),
        "room2": rng.choice(lex["rooms"][rng.choice(ROOMS)]),
        "polite": rng.choice(lex["polite"]),
        "polite_t": rng.choice(lex["polite_t"]),
        "connector": rng.choice(lex["connectors"]),
    }
    # Negative variants are within one family, with no label inferred from text.
    if family["kind"] != "OK" and family.get("variant", 0):
        pattern = ("ممكن " if family["variant"] == 1 else "لو سمحت ") + pattern
    # Apply discourse prefixes symmetrically so they cannot serve as a negative-only shortcut.
    if rng.random() < .20:
        pattern = rng.choice(["يا مساعد ", "بص ", "اسمع "]) + pattern
    return " ".join(pattern.format(**replacements).split())


def _noise(text: str, rng: random.Random) -> str:
    # Perturbations that survive arabic-light-v1 normalization and reflect Egyptian STT variants.
    recipes = [
        lambda x: x.replace("ة", "ه"),
        lambda x: x.replace("ة", "ه", 1),
        lambda x: x.replace(" في ", " ف ", 1),
        lambda x: x.replace(" في ال", " فال", 1),
        lambda x: x.replace("تكييف", "تكيف"),
        lambda x: x.replace("يا ريت", "ياريت"),
        lambda x: re.sub(r"ي\b", "ى", x),
        lambda x: x.replace("اقفل", "قفل", 1),
    ]
    noisy = rng.choice(recipes)(text)
    if rng.random() < .35:
        noisy = noisy.replace("ة", "ه")
    return text.replace("ة", "ه") if noisy == text else noisy


def _target(family: dict, device: str, room: str) -> dict:
    if family["kind"] == "OK":
        return canonical("OK", family["action"], device, room)
    return canonical("CLARIFY" if family["kind"] == "clarify" else "UNSUPPORTED")


def generate(root: Path, cfg: dict) -> dict:
    lex = _read_yaml(root / "data/definitions/lexicon.yaml")
    installations = load_installations(root / "configs/devices.yaml")
    rng = random.Random(cfg["seed"])
    allocated = assign_families(families(root), cfg["seed"])
    count = cfg["count"]
    split_sizes = {"train": round(count * cfg["split_fractions"]["train"]),
                   "val": round(count * cfg["split_fractions"]["val"])}
    split_sizes["test"] = count - sum(split_sizes.values())
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    challenge_texts = set()
    for name in ("dev_challenge", "final_challenge"):
        path = root / "data/challenge" / f"{name}.jsonl"
        if path.exists():
            challenge_texts.update(normalize(json.loads(line)["text"]) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    seen: dict[str, dict] = {}
    for split in SPLITS:
        reserved = {("FAN", "BEDROOM"), ("AC", "LIVING_ROOM")}
        coverage_pairs = [(device, room) for device in DEVICES for room in ROOMS
                          if split != "train" or (device, room) not in reserved]
        group = allocated[split]
        negatives = [f for f in group if f["kind"] != "OK"]
        positives = [f for f in group if f["kind"] == "OK"]
        desired_negative = round(split_sizes[split] * cfg["negative_fraction"])
        if desired_negative < len(negatives) or split_sizes[split] - desired_negative < len(positives):
            raise ValueError(f"Count {split_sizes[split]} in {split} cannot cover all families at the requested negative fraction")
        plan = positives + negatives
        plan += [rng.choice(positives) for _ in range(split_sizes[split] - desired_negative - len(positives))]
        neg_weights = [2.0 if f["kind"] == "clarify" else 1.5 if f["kind"] == "negation" else 1.0 for f in negatives]
        plan += rng.choices(negatives, weights=neg_weights, k=desired_negative - len(negatives))
        rng.shuffle(plan)
        ok_index = 0
        for family in plan:
            created = None
            for _ in range(cfg["max_attempts_per_example"]):
                if family["kind"] == "OK" and ok_index < len(coverage_pairs):
                    device, room = coverage_pairs[ok_index]
                else:
                    device, room = rng.choice(DEVICES), rng.choice(ROOMS)
                # Installed combinations reserved for the compositional challenge.
                if split == "train" and (device, room) in reserved:
                    continue
                text = _render(family, lex, rng, device, room)
                if split == "train" and rng.random() < .30:
                    text = _noise(text, rng)
                normalized = normalize(text)
                target = _target(family, device, room)
                if normalized in challenge_texts:
                    continue
                if normalized in seen:
                    if seen[normalized] != target:
                        raise ValueError(f"Contradictory normalized label: {normalized}")
                    continue
                seen[normalized] = target
                if family["kind"] == "OK":
                    ok_index += 1
                installed = bool(target["status"] == "OK" and room in installations[device])
                created = {"id": hashlib.sha256(f"{split}|{normalized}".encode()).hexdigest()[:16],
                           "text": text, "normalized_text": normalized, "target": target,
                           "template_family": family["id"], "source": "synthetic",
                           "reason": None if family["kind"] == "OK" else family["kind"],
                           "split": split,
                           "metadata": {"installed": installed, "expected_executable": installed}}
                break
            if created is None:
                raise ValueError(f"Could not generate {split}/{family['id']} uniquely after {cfg['max_attempts_per_example']} attempts; reduce count or add patterns")
            rows[split].append(created)
    out = root / "data/generated"
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split in SPLITS:
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[split]), encoding="utf-8")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (out / "preview.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "split", "text", "status", "action", "device", "room", "reason", "installed"])
        for split in SPLITS:
            for row in rows[split][:50]:
                writer.writerow([row["id"], split, row["text"], *(row["target"][k] for k in ("status", "action", "device", "room")), row["reason"], row["metadata"]["installed"]])
    manifest = {"generator_seed": cfg["seed"], "count": count, "sha256": hashes,
                "distributions": {split: {"status": dict(Counter(r["target"]["status"] for r in rows[split])),
                                          "reason": dict(Counter(r["reason"] for r in rows[split]))} for split in SPLITS}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
