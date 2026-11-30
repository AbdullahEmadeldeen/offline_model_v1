"""Causal decoder with tied embeddings; prefix is recomputed for each generated token."""
from __future__ import annotations

import torch
from torch import nn


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, cfg: dict):
        super().__init__()
        self.pad_id = pad_id
        self.context = cfg["max_context"]
        dim = cfg["d_model"]
        self.tokens = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.positions = nn.Embedding(self.context, dim)
        layer = nn.TransformerEncoderLayer(dim, cfg["heads"], cfg["ff_dim"], cfg["dropout"], batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.tokens.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: [batch, time]; causal: [time, time]; padding: [batch, time]
        length = ids.shape[1]
        if length > self.context:
            raise ValueError(f"Decoder context overflow: {length} > {self.context}")
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=ids.device), diagonal=1)
        padding = ids.eq(self.pad_id)
        positions = torch.arange(length, device=ids.device)[None, :]
        # x and hidden: [batch, time, d_model]
        x = self.tokens(ids) + self.positions(positions)
        hidden = self.blocks(x, mask=causal, src_key_padding_mask=padding)
        # logits: [batch, time, extended_vocab_size]
        return self.output(hidden)
