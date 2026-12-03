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


def prepare_tokenizer(root: Path, cfg: dict) -> dict:
    """Fit BPE only (never a model), audit every split, retain old tokenizers."""
    import json
    from .provenance import archive_active_data
    from .validate_data import read_jsonl, validate_generated, validate_challenge
    validate_generated(root, cfg)
    validate_challenge(root)
    archive_active_data(root)
    paths = {s: root / "data/generated" / f"{s}.jsonl" for s in ("train", "val", "test")}
    paths.update({p.stem: p for p in sorted((root / "data/challenge").glob("*.jsonl"))})
    rows = {name: read_jsonl(path) for name, path in paths.items()}
    candidate = root / "artifacts/tokenizer.candidate.json"
    tokenizer = train([r["text"] for r in rows["train"]], cfg["tokenizer_vocab_size"], candidate)
    train_words = {w for r in rows["train"] for w in normalize(r["text"]).split()}
    stats = {}
    for name, group in rows.items():
        if not group:
            stats[name] = {"rows": 0, "unique_words": 0, "word_occurrences": 0, "unseen_words": [],
                           "unknown_tokens": 0, "length_p95": 0, "length_max": 0}
            continue
        encoded = [encode(tokenizer, r["text"], cfg["max_input_tokens"])[0] for r in group]
        lengths = sorted(map(len, encoded))
        words = [w for r in group for w in normalize(r["text"]).split()]
        unknown = sum(ids.count(tokenizer.token_to_id("[UNK]")) for ids in encoded)
        if unknown:
            raise ValueError(f"{name} contains {unknown} unknown tokens; active tokenizer unchanged")
        stats[name] = {"rows": len(group), "unique_words": len(set(words)), "word_occurrences": len(words),
                       "unseen_words": sorted(set(words) - train_words), "unknown_tokens": unknown,
                       "length_p95": lengths[int(.95 * (len(lengths) - 1))], "length_max": lengths[-1]}
    meta = {"train_sha256": hashlib.sha256(paths["train"].read_bytes()).hexdigest(),
            "tokenizer_sha256": tokenizer_hash(candidate), "vocabulary_size": tokenizer.get_vocab_size(),
            "fit_split": "train", "splits": stats}
    candidate.replace(root / "artifacts/tokenizer.json")
    (root / "artifacts/tokenizer_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
