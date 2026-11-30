"""Desktop reference export; no embedded format is validated."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .inference import load_run, predict
from .normalization import VERSION
from .schema import ACTIONS, DEVICES, ROOMS, STATUSES


def export_run(root: Path, checkpoint: Path, examples: list[str]) -> Path:
    model, tokenizer, state = load_run(root, checkpoint)
    destination = checkpoint.parent / "export-v1"
    destination.mkdir(exist_ok=False)
    shutil.copy2(checkpoint, destination / "checkpoint.pt")
    shutil.copy2(root / "artifacts/tokenizer.json", destination / "tokenizer.json")
    shutil.copy2(root / "configs/devices.yaml", destination / "devices.yaml")
    tensors = [{"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype), "order": index}
               for index, (name, tensor) in enumerate(model.state_dict().items())]
    (destination / "weights_manifest.json").write_text(json.dumps({"version": 1, "tensors": tensors}, indent=2), encoding="utf-8")
    (destination / "label_maps.json").write_text(json.dumps({"status": STATUSES, "action": (*ACTIONS, "NONE"),
        "device": (*DEVICES, "NONE"), "room": (*ROOMS, "NONE")}, indent=2), encoding="utf-8")
    (destination / "normalization.json").write_text(json.dumps({**state["preprocessing_config"],
        "tokenizer_sha256": state["tokenizer_hash"]}, indent=2), encoding="utf-8")
    records = []
    for text in examples:
        record, diagnostics = predict(root, checkpoint, text)
        records.append({"text": text, "prediction": record, "diagnostics": diagnostics})
    (destination / "golden_float_reference.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination
