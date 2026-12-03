"""Semantic metrics with Wilson intervals; no synthetic score is treated as field accuracy."""
from __future__ import annotations

import math
import platform
import statistics
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .datasets import CommandDataset, collate_decoder, read_jsonl
from .inference import load_run, predict_decoder, predict_encoder
from .schema import FIELDS, canonical, load_capabilities, load_installations, validate_record


def wilson(successes: int, n: int) -> dict:
    if n == 0:
        return {"n": 0, "rate": None, "low": None, "high": None}
    z = 1.96
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"n": n, "rate": p, "low": center - margin, "high": center + margin}


def score_rows(
    rows: list[dict],
    predictions: list[dict | None],
    installations: dict,
    capabilities: dict | None = None,
) -> dict:
    if len(rows) != len(predictions):
        raise ValueError("IDs and predictions are not aligned")
    counts = defaultdict(lambda: [0, 0])
    examples = defaultdict(list)
    slices = defaultdict(lambda: [0, 0])
    fields = FIELDS
    for row, pred in zip(rows, predictions):
        gold = row["target"]
        valid = validate_record(pred, installations, capabilities)
        gold_valid = validate_record(gold, installations, capabilities)
        checks = {
            "exact": pred == gold,
            "executable_accuracy": valid.executable == gold_valid.executable,
        }
        checks.update({f"{field}_accuracy": isinstance(pred, dict) and pred.get(field) == gold[field] for field in fields})
        checks["false_execution"] = gold["status"] != "OK" and valid.executable
        checks["wrong_command_execution"] = (
            gold["status"] == "OK"
            and gold_valid.executable
            and valid.executable
            and any(pred[field] != gold[field] for field in fields[1:])
        )
        checks["rejection_valid"] = gold["status"] == "OK" and not valid.executable
        checks["sequence_valid"] = pred is not None
        checks["post_validation_valid"] = valid.reason not in ("SCHEMA", "STATUS", "NULL_RULE", "ENUM_OR_NONE", "NUMBER_RULE")
        for key, success in checks.items():
            eligible = (
                gold["status"] != "OK"
                if key == "false_execution"
                else gold["status"] == "OK" and gold_valid.executable
                if key in ("wrong_command_execution", "rejection_valid")
                else True
            )
            if eligible:
                counts[key][0] += int(success)
                counts[key][1] += 1
        slice_names = [f"status:{gold['status']}"]
        if gold["status"] == "OK":
            slice_names += [f"action:{gold['action']}", f"device:{gold['device']}", f"room:{gold['room']}"]
            if gold["action"] == "SET":
                counts["set_number_accuracy"][0] += int(isinstance(pred, dict) and pred.get("number") == gold["number"])
                counts["set_number_accuracy"][1] += 1
                slice_names.append(f"set_device:{gold['device']}")
        if row.get("reason"):
            slice_names.append(f"negative:{row['reason']}")
        if row.get("category"):
            slice_names.append(f"category:{row['category']}")
        for name in slice_names:
            slices[name][0] += int(checks["exact"])
            slices[name][1] += 1
        if not checks["exact"]:
            examples[row.get("category") or row.get("reason") or "OK"].append(
                {"id": row["id"], "text": row["text"], "gold": gold, "prediction": pred}
            )
    return {"metrics": {key: wilson(*pair) for key, pair in counts.items()},
            "exact_by_slice": {key: wilson(*pair) for key, pair in slices.items()}, "errors": dict(examples)}


def evaluate_checkpoint(root: Path, checkpoint: Path, rows: list[dict], threshold: float | None = None) -> dict:
    model, tokenizer, state = load_run(root, checkpoint)
    devices_path = root / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    raw, gated, diagnostics = [], [], []
    for row in rows:
        pred, diag = (
            predict_encoder(model, tokenizer, row["text"], state["max_input_tokens"])
            if state["kind"] == "encoder"
            else predict_decoder(model, tokenizer, row["text"], state["max_input_tokens"])
        )
        raw.append(pred)
        gated.append(canonical("CLARIFY") if threshold is not None and diag["gate_score"] < threshold else pred)
        diagnostics.append({"id": row["id"], **diag})
    return {
        "ids": [r["id"] for r in rows],
        "raw": score_rows(rows, raw, installations, capabilities),
        "post_validation": score_rows(rows, gated, installations, capabilities),
        "diagnostics": diagnostics,
    }


def fit_threshold(root: Path, checkpoint: Path, target_rate: float) -> tuple[float | None, str]:
    import hashlib
    _, _, state = load_run(root, checkpoint)
    current_hash = hashlib.sha256((root / "data/generated/manifest.json").read_bytes()).hexdigest()
    if state.get("data_manifest_hash") != current_hash:
        raise ValueError("Cannot fit a gate on a different dataset revision from the checkpoint")
    rows = read_jsonl(root / "data/generated/val.jsonl")
    result = evaluate_checkpoint(root, checkpoint, rows)
    scores = [d["gate_score"] for d in result["diagnostics"]]
    false_metric = result["raw"]["metrics"].get("false_execution", {})
    if false_metric.get("n", 0) < 20 or (false_metric.get("rate") or 0) * false_metric["n"] < 3:
        return None, "Too few false-execution errors on validation to identify a gate"
    candidates = sorted(set(scores))
    devices_path = root / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    model, tokenizer, state = load_run(root, checkpoint)
    predictions = [
        (
            predict_encoder(model, tokenizer, row["text"], state["max_input_tokens"])[0]
            if state["kind"] == "encoder"
            else predict_decoder(model, tokenizer, row["text"], state["max_input_tokens"])[0]
        )
        for row in rows
    ]
    for threshold in candidates:
        false_exec = sum(
            row["target"]["status"] != "OK"
            and score >= threshold
            and validate_record(pred, installations, capabilities).executable
            for row, score, pred in zip(rows, scores, predictions)
        )
        non_ok = sum(row["target"]["status"] != "OK" for row in rows)
        if false_exec / non_ok <= target_rate:
            return threshold, f"Validation target false-execution rate <= {target_rate}"
    return None, "No validation threshold met the target; no gate"


def benchmark(root: Path, checkpoint: Path, text: str, samples: int = 100, warmup: int = 10) -> dict:
    model, tokenizer, state = load_run(root, checkpoint)
    devices_path = root / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    device = next(model.parameters()).device

    def once():
        prediction, _ = (
            predict_encoder(model, tokenizer, text, state["max_input_tokens"])
            if state["kind"] == "encoder"
            else predict_decoder(model, tokenizer, text, state["max_input_tokens"])
        )
        validate_record(prediction, installations, capabilities)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):
        once()
    times = []
    for _ in range(samples):
        sync()
        started = time.perf_counter()
        once()
        sync()
        times.append((time.perf_counter() - started) * 1000)
    ordered = sorted(times)
    return {
        "median_ms": statistics.median(times),
        "p95_ms": ordered[max(0, math.ceil(0.95 * samples) - 1)],
        "samples": samples,
        "warmup": warmup,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "gpu_synchronized": device.type == "cuda",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "method": "batch-one normalize, tokenize, predict, validate; checkpoint preloaded",
    }


@torch.no_grad()
def teacher_forced_token_accuracy(root: Path, checkpoint: Path, rows: list[dict]) -> dict | None:
    model, tokenizer, state = load_run(root, checkpoint)
    if state["kind"] != "decoder":
        return None
    dataset = CommandDataset(rows, tokenizer, state["max_input_tokens"], "decoder", model.context)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=partial(collate_decoder, pad=tokenizer.token_to_id("[PAD]")),
    )
    correct = total = 0
    for ids, labels in loader:
        logits = model(ids)
        mask = labels.ne(-100)
        correct += int((logits.argmax(-1).eq(labels) & mask).sum())
        total += int(mask.sum())
    return {
        "n_tokens": total,
        "accuracy": correct / total if total else None,
        "note": "Teacher-forced token accuracy is auxiliary; semantic scores use autoregressive generation",
    }
