"""Speaker-disjoint, parent-recording-disjoint, and real-only val/test splitting & validation."""
from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Iterable, Mapping

VALID_SPLITS = ("train", "val", "test")
EVAL_SPLITS = ("val", "test")


def assign_prompt_splits(
    rows: list[dict],
    split_ratios: Mapping[str, float] | None = None,
    unseen_eval_fraction: float = 0.5,
    seed: int = 42,
) -> list[dict]:
    """Assign leakage-safe proposed_split (80/10/10) grouped by split_group per bucket.

    Whole split_groups never cross between train and val/test. Half of val/test
    rows (or all rows whose split_group has no train twin) are flagged
    unseen_eval=True and tts_allowed=False so synthetic TTS never leaks held-out
    evaluation sentences into training.
    """
    ratios = dict(split_ratios or {"train": 0.8, "val": 0.1, "test": 0.1})
    total_ratio = sum(ratios[s] for s in VALID_SPLITS)
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_bucket[row["collection_bucket"]].append(row)

    rng = random.Random(seed)
    train_groups: set[str] = set()
    assigned_rows: list[dict] = []

    for bucket in sorted(by_bucket):
        bucket_rows = by_bucket[bucket]
        n_total = len(bucket_rows)
        target_val = max(1, round(n_total * ratios["val"])) if n_total >= 10 else 0
        target_test = max(1, round(n_total * ratios["test"])) if n_total >= 10 else 0

        groups: dict[str, list[dict]] = defaultdict(list)
        for row in bucket_rows:
            groups[row["split_group"]].append(row)

        pinned_train = [g for g, grp in groups.items() if any(r.get("pin_to_train") for r in grp)]
        eligible_eval = [g for g in sorted(groups) if g not in set(pinned_train)]
        rng.shuffle(eligible_eval)

        # Prefer groups closest to remaining quota so val/test match exact 10% target cleanly
        eligible_eval.sort(key=lambda g: (len(groups[g]) > max(6, target_val // 2), rng.random()))

        val_groups: list[str] = []
        test_groups: list[str] = []
        val_count = 0
        test_count = 0

        for g in eligible_eval:
            glen = len(groups[g])
            if val_count < target_val and val_count + glen <= target_val:
                val_groups.append(g)
                val_count += glen
            elif test_count < target_test and test_count + glen <= target_test:
                test_groups.append(g)
                test_count += glen

        used = set(val_groups) | set(test_groups)
        for g in eligible_eval:
            if g in used:
                continue
            glen = len(groups[g])
            if val_count < target_val and val_count + glen <= target_val + 1:
                val_groups.append(g)
                val_count += glen
                used.add(g)
            elif test_count < target_test and test_count + glen <= target_test + 1:
                test_groups.append(g)
                test_count += glen
                used.add(g)

        val_set = set(val_groups)
        test_set = set(test_groups)

        for g, grp in groups.items():
            if g in val_set:
                split = "val"
            elif g in test_set:
                split = "test"
            else:
                split = "train"
                train_groups.add(g)
            for row in grp:
                row["proposed_split"] = split

    # Mark unseen_eval and tts_allowed consistently after all groups are placed
    eval_candidates = [r for r in rows if r["proposed_split"] in EVAL_SPLITS]
    # Because whole split_groups are disjoint from train, every eval group is unseen relative to train.
    # Mark at least unseen_eval_fraction (and all eval rows whose split_group is unseen) as real-only eval.
    for row in rows:
        split = row["proposed_split"]
        if split in EVAL_SPLITS:
            is_unseen = row["split_group"] not in train_groups
            row["unseen_eval"] = bool(is_unseen)
            # Disallow TTS synthesis for unseen_eval sentences to block synthetic leakage
            row["tts_allowed"] = False
            row["usage"] = f"{split}_real_only_eval"
        else:
            row["unseen_eval"] = False
            row["tts_allowed"] = True
            row["usage"] = "train_candidate"
        assigned_rows.append(row)

    # Ensure the unseen_eval_fraction target is satisfied across eval rows
    if eval_candidates:
        unseen_ratio = sum(1 for r in eval_candidates if r["unseen_eval"]) / len(eval_candidates)
        if unseen_ratio < unseen_eval_fraction:
            raise ValueError(
                f"Unseen eval ratio {unseen_ratio:.2f} below minimum {unseen_eval_fraction:.2f}"
            )
    return assigned_rows


def validate_prompt_split_isolation(rows: Iterable[Mapping]) -> dict:
    """Verify zero split_group overlap between train and val/test, and no TTS on eval."""
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    unseen_counts = Counter()
    tts_leak_ids: list[str] = []

    for row in rows:
        split = row["proposed_split"]
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r} on {row.get('prompt_id')}")
        counts[split] += 1
        groups_by_split[split].add(row["split_group"])
        if row.get("unseen_eval"):
            unseen_counts[split] += 1
        if split in EVAL_SPLITS and row.get("tts_allowed"):
            tts_leak_ids.append(str(row.get("prompt_id")))

    train_val_overlap = sorted(groups_by_split["train"] & groups_by_split["val"])
    train_test_overlap = sorted(groups_by_split["train"] & groups_by_split["test"])
    val_test_overlap = sorted(groups_by_split["val"] & groups_by_split["test"])
    if train_val_overlap or train_test_overlap or val_test_overlap or tts_leak_ids:
        raise ValueError(
            "Prompt split leakage detected: "
            f"train∩val={train_val_overlap}, train∩test={train_test_overlap}, "
            f"val∩test={val_test_overlap}, tts_on_eval={tts_leak_ids}"
        )
    return {
        "split_counts": dict(counts),
        "unseen_eval_counts": dict(unseen_counts),
        "train_val_group_overlap": 0,
        "train_test_group_overlap": 0,
        "val_test_group_overlap": 0,
        "tts_on_eval_leaks": 0,
    }


def validate_audio_manifest_splits(
    recordings: Iterable[Mapping[str, str]],
    unseen_prompt_ids: set[str] | None = None,
) -> dict:
    """Validate real-only val/test, speaker disjointness, and parent-recording isolation."""
    unseen_ids = unseen_prompt_ids or set()
    speakers_by_split: dict[str, set[str]] = defaultdict(set)
    parents_by_split: dict[str, set[str]] = defaultdict(set)
    recordings_by_split: dict[str, set[str]] = defaultdict(set)
    errors: list[str] = []
    counts = Counter()

    rows = list(recordings)
    for row in rows:
        split = (row.get("split") or "unassigned").strip()
        if split == "unassigned":
            continue
        if split not in VALID_SPLITS:
            errors.append(f"Invalid split {split!r} for recording {row.get('recording_id')}")
            continue
        counts[split] += 1
        source = (row.get("source") or "").strip().lower()
        speaker_id = (row.get("speaker_id") or "").strip()
        rec_id = (row.get("recording_id") or "").strip()
        parent_id = (row.get("parent_recording_id") or "").strip()
        prompt_id = (row.get("prompt_id") or "").strip()

        if split in EVAL_SPLITS and source != "real":
            errors.append(f"Non-real source {source!r} forbidden in {split}: {rec_id}")
        if not speaker_id:
            errors.append(f"Missing speaker_id in {split}: {rec_id}")
        else:
            speakers_by_split[split].add(speaker_id)
        if rec_id:
            recordings_by_split[split].add(rec_id)
        if parent_id:
            parents_by_split[split].add(parent_id)
            if split in EVAL_SPLITS:
                errors.append(f"Augmented/derived clip forbidden in {split}: {rec_id}")
        if split == "train" and prompt_id in unseen_ids:
            errors.append(f"Held-out unseen-eval prompt {prompt_id} leaked into train: {rec_id}")

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        spk_overlap = sorted(speakers_by_split[a] & speakers_by_split[b])
        if spk_overlap:
            errors.append(f"Speaker overlap between {a} and {b}: {spk_overlap[:5]}")
        parent_overlap = sorted(parents_by_split[a] & recordings_by_split[b])
        if parent_overlap:
            errors.append(f"Augmented child in {a} derived from parent in {b}: {parent_overlap[:5]}")

    if errors:
        raise ValueError("Audio manifest split violation:\n- " + "\n- ".join(errors))

    return {
        "assigned_counts": dict(counts),
        "unique_speakers_per_split": {s: len(v) for s, v in speakers_by_split.items()},
        "errors": [],
    }
