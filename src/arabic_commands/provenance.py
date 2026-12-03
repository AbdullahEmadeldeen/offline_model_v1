"""Keep dataset/tokenizer revisions and existing checkpoints reproducible."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def archive_active_data(root: Path) -> None:
    manifest = root / "data/generated/manifest.json"
    if not manifest.exists():
        return
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    destination = root / "artifacts/data_snapshots" / digest
    if not destination.exists():
        destination.mkdir(parents=True)
        shutil.copytree(root / "data/generated", destination / "generated")
    tokenizer = root / "artifacts/tokenizer.json"
    if tokenizer.exists():
        token_hash = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        token_destination = root / "artifacts/tokenizer_snapshots" / f"{token_hash}.json"
        token_destination.parent.mkdir(parents=True, exist_ok=True)
        if not token_destination.exists():
            shutil.copy2(tokenizer, token_destination)


def resolve_tokenizer(root: Path, checkpoint: Path, expected_hash: str) -> Path:
    candidates = [checkpoint.parent / "tokenizer.json", root / "artifacts/tokenizer.json",
                  root / "artifacts/tokenizer_snapshots" / f"{expected_hash}.json"]
    for path in candidates:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
            return path
    raise ValueError("No tokenizer matching checkpoint; restore its original tokenizer")


def verify_training_inputs(root: Path, cfg: dict) -> None:
    from .data_contract import DATA_VERSION
    from .validate_data import validate_generated, validate_challenge
    validate_generated(root, cfg)
    validate_challenge(root)
    manifest = root / "data/generated/manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if doc.get("version") != DATA_VERSION:
        raise ValueError("Regenerate the dataset with the current encoder generator")
    if doc.get("config") != cfg:
        # Training budgets may change without changing generated data.
        for key in ("seed", "count", "split_fractions", "negative_fraction", "require_pair_coverage"):
            if doc.get("config", {}).get(key) != cfg.get(key):
                raise ValueError(f"Dataset/config mismatch: {key}")
    sidecar = root / "artifacts/tokenizer_metadata.json"
    if not sidecar.exists():
        raise ValueError("Build the tokenizer for this dataset before encoder training")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if meta["train_sha256"] != doc["sha256"]["train"]:
        raise ValueError("Tokenizer was fitted on a different training split")
    if meta["tokenizer_sha256"] != hashlib.sha256((root / "artifacts/tokenizer.json").read_bytes()).hexdigest():
        raise ValueError("Tokenizer hash does not match its provenance")
