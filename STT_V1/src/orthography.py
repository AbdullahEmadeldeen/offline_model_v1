"""Explicit spelling policy; never infer commands or globally replace ya/ha."""
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / 'data/definitions/orthography.json'


def canonicalize(text):
    # Lazy import avoids the preparation module's import cycle.
    from data_preparation import normalize_transcript
    policy = json.loads(POLICY_PATH.read_text(encoding='utf-8'))
    aliases = policy['token_aliases']
    return ' '.join(aliases.get(token, token) for token in normalize_transcript(text).split())
