"""Explicit spelling policy; never infer commands or globally replace ya/ha."""
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / 'data/definitions/orthography.json'
TASHKEEL_PATH = Path(__file__).resolve().parents[1] / 'data/definitions/tts_tashkeel.json'


def canonicalize(text):
    # Lazy import avoids the preparation module's import cycle.
    from data_preparation import normalize_transcript
    policy = json.loads(POLICY_PATH.read_text(encoding='utf-8'))
    aliases = policy['token_aliases']
    return ' '.join(aliases.get(token, token) for token in normalize_transcript(text).split())


def diacritize_for_tts(text):
    """Apply word-level Egyptian Arabic diacritics to prompt_text without altering base letters."""
    from data_preparation import normalize_transcript
    plain = normalize_transcript(text)
    if not TASHKEEL_PATH.is_file():
        return plain
    mapping = json.loads(TASHKEEL_PATH.read_text(encoding='utf-8'))['tokens']
    diacritized = ' '.join(mapping.get(token, token) for token in plain.split())
    if normalize_transcript(diacritized) != plain:
        raise ValueError(f'Tashkeel altered base characters for: {plain}')
    return diacritized
