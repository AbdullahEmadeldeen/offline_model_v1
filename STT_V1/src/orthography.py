"""Explicit spelling policy; preserve genuine spoken distinctions and never infer commands."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import unicodedata

POLICY_PATH = Path(__file__).resolve().parents[1] / "data/definitions/orthography.json"
TASHKEEL_PATH = Path(__file__).resolve().parents[1] / "data/definitions/tts_tashkeel.json"

_FOLD_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})


def normalize_plain_text(text: str) -> str:
    """Strip Arabic diacritics and tatweel while keeping base letters intact."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        c
        for c in text
        if c != "ـ" and not (unicodedata.category(c) == "Mn" and "ARABIC" in unicodedata.name(c, ""))
    )
    return " ".join(text.split())


@lru_cache(maxsize=4)
def _load_policy(policy_path: str) -> dict:
    return json.loads(Path(policy_path).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _load_tashkeel(tashkeel_path: str) -> dict[str, str]:
    return json.loads(Path(tashkeel_path).read_text(encoding="utf-8"))["tokens"]


def clear_orthography_caches() -> None:
    """Clear cached JSON definitions after on-disk edits."""
    _load_policy.cache_clear()
    _load_tashkeel.cache_clear()


def canonicalize(text: str) -> str:
    """Standardize explicit spelling inconsistencies without folding genuine variants."""
    plain = normalize_plain_text(text)
    if not plain:
        return ""
    aliases = _load_policy(str(POLICY_PATH))["token_aliases"]
    return " ".join(aliases.get(token, token) for token in plain.split())


def human_prompt_text(text: str) -> str:
    """Clean human-readable Egyptian Arabic without heavy tashkeel."""
    return canonicalize(text)


def diacritize_for_tts(text: str, strict: bool = False) -> str:
    """Apply reviewed Egyptian Arabic diacritics for TTS without altering base letters."""
    plain = canonicalize(text)
    if not plain or not TASHKEEL_PATH.is_file():
        return plain
    mapping = _load_tashkeel(str(TASHKEEL_PATH))
    out_tokens: list[str] = []
    missing: list[str] = []
    for token in plain.split():
        if token not in mapping:
            missing.append(token)
            out_tokens.append(token)
        else:
            out_tokens.append(mapping[token])
    if strict and missing:
        raise ValueError(f"Missing tts_tashkeel entries for: {sorted(set(missing))}")
    diacritized = " ".join(out_tokens)
    if normalize_plain_text(diacritized) != plain:
        raise ValueError(f"Tashkeel altered base characters for: {plain}")
    return diacritized


def detect_spelling_inconsistencies(texts: list[str]) -> list[dict]:
    """Identify tokens that differ only by alef-hamza, ta-marbuta/ha, or alef-maksura/ya.

    Deliberately preserved lexical contrasts listed in orthography.json
    (e.g., على vs علي) are excluded from the warning list.
    """
    policy = _load_policy(str(POLICY_PATH))
    allowed_pairs = {
        tuple(sorted(pair)) for pair in policy.get("lexical_pairs_kept_separate", [])
    }
    groups: dict[str, set[str]] = defaultdict(set)
    for text in texts:
        for token in text.split():
            groups[token.translate(_FOLD_MAP)].add(token)
    inconsistencies: list[dict] = []
    for key, variants in sorted(groups.items()):
        if len(variants) <= 1:
            continue
        sorted_variants = sorted(variants)
        if tuple(sorted_variants) in allowed_pairs:
            continue
        inconsistencies.append({"folded_key": key, "variants": sorted_variants})
    return inconsistencies
