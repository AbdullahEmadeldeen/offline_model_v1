"""Shared budget, reproducible training, and unique checkpoints."""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .datasets import CommandDataset, collate_decoder, collate_encoder, read_jsonl
from .decoder import Decoder
from .encoder import Encoder, masked_loss
from .normalization import VERSION, CONFIG
from .schema import HEAD_SIZES, label_maps
from .tokenizer import extended_vocab_size, load, tokenizer_hash


def choose_device(cfg: dict) -> torch.device:
    name = cfg["device"]
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(root: Path, cfg: dict, tokenizer, split: str, kind: str) -> DataLoader:
    rows = read_jsonl(root / "data/generated" / f"{split}.jsonl")
    dataset = CommandDataset(rows, tokenizer, cfg["max_input_tokens"], kind, cfg["model"]["max_context"])
    pad = tokenizer.token_to_id("[PAD]")
    collate = partial(collate_encoder if kind == "encoder" else collate_decoder, pad=pad)
    return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=(split == "train"),
                      num_workers=cfg["num_workers"], collate_fn=collate)


def _loss(kind: str, model, batch, device: torch.device, label_smoothing: float = 0.0) -> torch.Tensor:
    ids, labels = (tensor.to(device) for tensor in batch)
    logits = model(ids)
    if kind == "encoder":
        return masked_loss(logits, labels, label_smoothing=label_smoothing)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )


def train_one(root: Path, cfg: dict, kind: str, seed: int) -> Path:
    if kind != "encoder":
        raise ValueError("v1.2 supports encoder training only; legacy decoder cannot encode this schema")
    from .provenance import verify_training_inputs
    verify_training_inputs(root, cfg)
    seed_all(seed)
    tokenizer_path = root / "artifacts/tokenizer.json"
    tokenizer = load(tokenizer_path)
    pad = tokenizer.token_to_id("[PAD]")
    model = Encoder(tokenizer.get_vocab_size(), pad, cfg["model"], cfg["max_input_tokens"]) if kind == "encoder" else Decoder(extended_vocab_size(tokenizer), pad, cfg["model"])
    device = choose_device(cfg)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["learning_rate"] * 0.1)
        if cfg.get("lr_schedule") == "cosine"
        else None
    )
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    train_loader = _loader(root, cfg, tokenizer, "train", kind)
    val_loader = _loader(root, cfg, tokenizer, "val", kind)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = root / "artifacts/runs" / f"{kind}-seed{seed}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    import shutil
    shutil.copy2(tokenizer_path, run_dir / "tokenizer.json")
    shutil.copy2(root / "artifacts/tokenizer_metadata.json", run_dir / "tokenizer_metadata.json")
    shutil.copy2(root / "data/generated/manifest.json", run_dir / "data_manifest.json")
    history, best = [], float("inf")
    data_hash = hashlib.sha256((root / "data/generated/manifest.json").read_bytes()).hexdigest()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(kind, model, batch, device, label_smoothing=label_smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            train_losses.append(float(loss.item()))
        if scheduler is not None:
            scheduler.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                val_losses.append(float(_loss(kind, model, batch, device).item()))
        row = {"epoch": epoch, "train_loss": sum(train_losses) / len(train_losses),
               "val_loss": sum(val_losses) / len(val_losses)}
        history.append(row)
        print(f"[{kind} seed={seed}] epoch {epoch}/{cfg['epochs']} train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f}", flush=True)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({"kind": kind, "model_state": model.state_dict(), "model_config": cfg["model"],
                        "max_input_tokens": cfg["max_input_tokens"], "seed": seed,
                        "head_sizes": HEAD_SIZES,
                        "label_maps": label_maps(),
                        "tokenizer_hash": tokenizer_hash(tokenizer_path), "data_manifest_hash": data_hash,
                        "normalization_version": VERSION, "preprocessing_config": {**CONFIG, "max_input_tokens": cfg["max_input_tokens"]},
                        "history": history.copy(),
                        "optimizer_state": optimizer.state_dict()}, run_dir / "best.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return run_dir
