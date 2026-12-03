"""Rows and batch collation for encoder and legacy decoder."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .schema import ACTIONS, DEVICES, NUMBERS, ROOMS, STATUSES
from .tokenizer import encode, output_ids


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def target_tokens(target: dict) -> list[str]:
    if target["status"] == "OK":
        return ["<OK>", f'<{target["action"]}>', f'<{target["device"]}>', f'<{target["room"]}>', "<END>"]
    return [f'<{target["status"]}>', "<END>"]


class CommandDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_input_tokens: int, mode: str, max_context: int):
        if mode != "encoder":
            raise ValueError("v1.2 datasets support encoder only; legacy decoder schema is incomplete")
        self.rows, self.tokenizer, self.maximum, self.mode, self.context = rows, tokenizer, max_input_tokens, mode, max_context
        self.control = output_ids(tokenizer)
        self.pad = tokenizer.token_to_id("[PAD]")
        self.sep = tokenizer.token_to_id("[SEP]")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ids, _ = encode(self.tokenizer, row["text"], self.maximum)
        target = row["target"]
        if self.mode == "encoder":
            return ids, [
                STATUSES.index(target["status"]),
                ACTIONS.index(target["action"]) if target["action"] is not None else len(ACTIONS),
                DEVICES.index(target["device"]) if target["device"] is not None else len(DEVICES),
                ROOMS.index(target["room"]) if target["room"] is not None else len(ROOMS),
                NUMBERS.index(target["number"]) if target["number"] is not None else len(NUMBERS),
            ]
        sequence = ids + [self.sep] + [self.control[t] for t in target_tokens(target)]
        if len(sequence) > self.context:
            raise ValueError(f"Decoder context overflow: {len(sequence)} > {self.context}")
        return sequence, len(ids)  # separator index; loss starts at following token


def collate_encoder(batch, pad: int):
    width = max(len(x[0]) for x in batch)
    ids = torch.tensor([x[0] + [pad] * (width - len(x[0])) for x in batch], dtype=torch.long)
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    return ids, labels


def collate_decoder(batch, pad: int):
    width = max(len(x[0]) for x in batch)
    inputs, labels = [], []
    for sequence, sep_index in batch:
        padded = sequence + [pad] * (width - len(sequence))
        inputs.append(padded[:-1])
        # At position sep_index the model predicts the first output token.
        labels.append([-100] * sep_index + sequence[sep_index + 1 :] + [-100] * (width - len(sequence)))
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
