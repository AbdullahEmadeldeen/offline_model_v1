"""Local BPE over training text; decoder tokens are separate from input BPE."""
from __future__ import annotations

import hashlib
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from .normalization import normalize

SPECIAL = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"]
OUTPUT = ["<OK>", "<CLARIFY>", "<UNSUPPORTED>", "<TURN_ON>", "<TURN_OFF>",
          "<LIGHT>", "<FAN>", "<AC>", "<LIVING_ROOM>", "<BEDROOM>",
          "<KIDS_ROOM>", "<KITCHEN>", "<BATHROOM>", "<END>"]


def train(texts: list[str], size: int, destination: Path) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # Output grammar tokens are deliberately absent: user text cannot become output control IDs.
    trainer = trainers.BpeTrainer(vocab_size=size, special_tokens=SPECIAL, min_frequency=2)
    tokenizer.train_from_iterator((normalize(t) for t in texts), trainer=trainer)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination))
    return tokenizer


def load(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def tokenizer_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tokenizer: Tokenizer, text: str, maximum: int) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer.encode(normalize(text), add_special_tokens=False)
    ids = [tokenizer.token_to_id("[BOS]"), *encoded.ids, tokenizer.token_to_id("[EOS]")]
    if len(ids) > maximum:
        raise ValueError(f"Input has {len(ids)} tokens, above max_input_tokens={maximum}")
    return ids, [(0, 0), *encoded.offsets, (0, 0)]


def extended_vocab_size(tokenizer: Tokenizer) -> int:
    return tokenizer.get_vocab_size() + len(OUTPUT)


def output_ids(tokenizer: Tokenizer) -> dict[str, int]:
    base = tokenizer.get_vocab_size()
    return {name: base + i for i, name in enumerate(OUTPUT)}
