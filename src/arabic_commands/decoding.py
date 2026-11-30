"""Finite-state output grammar independent of the reference label and input words."""
from __future__ import annotations

import torch

from .schema import canonical
from .tokenizer import output_ids


def allowed(prefix: list[str]) -> list[str]:
    if not prefix:
        return ["<OK>", "<CLARIFY>", "<UNSUPPORTED>"]
    if prefix[0] in ("<CLARIFY>", "<UNSUPPORTED>"):
        return ["<END>"] if len(prefix) == 1 else []
    if prefix[0] != "<OK>":
        return []
    steps = {1: ["<TURN_ON>", "<TURN_OFF>"], 2: ["<LIGHT>", "<FAN>", "<AC>"],
             3: ["<LIVING_ROOM>", "<BEDROOM>", "<KIDS_ROOM>", "<KITCHEN>", "<BATHROOM>"], 4: ["<END>"]}
    return steps.get(len(prefix), [])


def parse(tokens: list[str]) -> dict | None:
    prefix = []
    for token in tokens:
        if token not in allowed(prefix):
            return None
        prefix.append(token)
    if not prefix or prefix[-1] != "<END>":
        return None
    if prefix[0] == "<OK>" and len(prefix) == 5:
        return canonical("OK", *(token[1:-1] for token in prefix[1:4]))
    if prefix[0] in ("<CLARIFY>", "<UNSUPPORTED>") and len(prefix) == 2:
        return canonical(prefix[0][1:-1])
    return None


@torch.no_grad()
def generate(model, input_ids: list[int], tokenizer, max_output: int = 8) -> tuple[dict | None, list[str], float]:
    control = output_ids(tokenizer)
    reverse = {value: key for key, value in control.items()}
    sep = tokenizer.token_to_id("[SEP]")
    sequence = input_ids + [sep]
    if len(sequence) + max_output - 1 > model.context:
        raise ValueError("Decoder context cannot hold the maximum generated output")
    tokens, probabilities = [], []
    device = next(model.parameters()).device
    for _ in range(max_output):
        logits = model(torch.tensor([sequence], dtype=torch.long, device=device))[0, -1]
        legal = allowed(tokens)
        if not legal:
            break
        choices = torch.tensor([control[t] for t in legal], device=device)
        local = logits[choices].softmax(0)
        selected = int(local.argmax())
        token = legal[selected]
        probabilities.append(float(logits.softmax(0)[control[token]].item()))
        sequence.append(control[token])
        tokens.append(token)
        if token == "<END>":
            break
    return parse(tokens), tokens, min(probabilities) if probabilities else 0.0
