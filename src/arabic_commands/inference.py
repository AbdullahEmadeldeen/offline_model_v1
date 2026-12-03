"""One prediction API per model with canonical output and separate diagnostics."""
from __future__ import annotations

from pathlib import Path

import torch

from .decoder import Decoder
from .decoding import generate
from .encoder import Encoder
from .normalization import CONFIG, VERSION, normalize
from .schema import (
    ACTIONS,
    DEVICES,
    HEAD_SIZES,
    NUMBERS,
    ROOMS,
    STATUSES,
    canonical,
    load_capabilities,
    load_installations,
    validate_record,
)
from .tokenizer import encode, extended_vocab_size, load, tokenizer_hash


def load_run(root: Path, checkpoint: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["kind"] != "encoder":
        raise ValueError("v1.2 inference supports encoder checkpoints only")
    from .provenance import resolve_tokenizer
    tokenizer_path = resolve_tokenizer(root, checkpoint, state["tokenizer_hash"])
    tokenizer = load(tokenizer_path)
    if (
        state["tokenizer_hash"] != tokenizer_hash(tokenizer_path)
        or state["normalization_version"] != VERSION
        or state["preprocessing_config"] != {**CONFIG, "max_input_tokens": state["max_input_tokens"]}
    ):
        raise ValueError("Tokenizer or normalization differs from checkpoint")
    cfg = state["model_config"]
    pad = tokenizer.token_to_id("[PAD]")
    head_sizes = tuple(state.get("head_sizes", HEAD_SIZES))
    model = (
        Encoder(tokenizer.get_vocab_size(), pad, cfg, state["max_input_tokens"], head_sizes=head_sizes)
        if state["kind"] == "encoder"
        else Decoder(extended_vocab_size(tokenizer), pad, cfg)
    )
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, tokenizer, state


@torch.no_grad()
def predict_encoder(model: Encoder, tokenizer, text: str, max_input_tokens: int) -> tuple[dict, dict]:
    ids, offsets = encode(tokenizer, text, max_input_tokens)
    device = next(model.parameters()).device
    logits = model(torch.tensor([ids], dtype=torch.long, device=device))
    indexes = [int(head[0].argmax()) for head in logits]
    scores = [float(head[0].softmax(0).max().item()) for head in logits]
    status = STATUSES[indexes[0]]
    record = canonical(status)
    if status == "OK":
        record = canonical(
            status,
            (*ACTIONS, None)[indexes[1]],
            (*DEVICES, None)[indexes[2]],
            (*ROOMS, None)[indexes[3]],
            (*NUMBERS, None)[indexes[4]],
        )
    return record, {
        "raw_head_indexes": indexes,
        "head_max_probabilities": scores,
        "gate_score": min(scores),
        "offsets": offsets,
    }


@torch.no_grad()
def predict_decoder(model: Decoder, tokenizer, text: str, max_input_tokens: int) -> tuple[dict | None, dict]:
    ids, offsets = encode(tokenizer, text, max_input_tokens)
    record, tokens, score = generate(model, ids, tokenizer)
    return record, {
        "generated_tokens": tokens,
        "sequence_valid": record is not None,
        "gate_score": score,
        "offsets": offsets,
    }


def predict(root: Path, checkpoint: Path, text: str, threshold: float | None = None) -> tuple[dict | None, dict]:
    model, tokenizer, state = load_run(root, checkpoint)
    raw, details = (
        predict_encoder(model, tokenizer, text, state["max_input_tokens"])
        if state["kind"] == "encoder"
        else predict_decoder(model, tokenizer, text, state["max_input_tokens"])
    )
    gated = raw if raw is not None else canonical("UNSUPPORTED")
    if threshold is not None and details["gate_score"] < threshold:
        gated = canonical("CLARIFY")
    devices_path = root / "configs/devices.yaml"
    verdict = validate_record(gated, load_installations(devices_path), load_capabilities(devices_path))
    details.update(
        {
            "raw_model_output": raw,
            "post_gate_output": gated,
            "validation_reason": verdict.reason,
            "executable": verdict.executable,
            "normalized_text": normalize(text),
            "threshold": threshold,
        }
    )
    return gated, details
