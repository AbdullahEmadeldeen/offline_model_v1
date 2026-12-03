"""Multi-head classification encoder."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .schema import HEAD_SIZES


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, cfg: dict, max_input: int, head_sizes: tuple[int, ...] = HEAD_SIZES):
        super().__init__()
        self.pad_id = pad_id
        self.head_sizes = tuple(head_sizes)
        dim = cfg["d_model"]
        self.tokens = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.positions = nn.Embedding(max_input, dim)
        layer = nn.TransformerEncoderLayer(dim, cfg["heads"], cfg["ff_dim"], cfg["dropout"], batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.heads = nn.ModuleList([nn.Linear(dim, n) for n in self.head_sizes])

    def forward(self, ids: torch.Tensor) -> list[torch.Tensor]:
        # ids: [batch, time]; mask: [batch, time]
        mask = ids.eq(self.pad_id)
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        # embeddings and encoded: [batch, time, d_model]
        x = self.tokens(ids) + self.positions(positions)
        encoded = self.blocks(x, src_key_padding_mask=mask)
        # pooled: [batch, d_model], excluding padded time steps
        valid = (~mask).unsqueeze(-1)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1)
        # logits: [batch, 3], [batch, 6], [batch, 6], [batch, 10], [batch, 26]
        return [head(pooled) for head in self.heads]


def masked_loss(logits: list[torch.Tensor], labels: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    # labels: [batch, 5]. Only OK (status index zero) supervises action/device/room/number heads.
    total = F.cross_entropy(logits[0], labels[:, 0], label_smoothing=label_smoothing)
    ok = labels[:, 0].eq(0)
    if ok.any():
        total = total + sum(
            F.cross_entropy(head[ok], labels[ok, i], label_smoothing=label_smoothing)
            for i, head in enumerate(logits[1:], 1)
        )
    return total
