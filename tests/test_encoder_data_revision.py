from collections import defaultdict
from pathlib import Path
import copy
import json
import shutil

import pytest
import yaml

from arabic_commands.data_contract import structural_key
from arabic_commands.generate_data import assign_families, families, generate
from arabic_commands.provenance import verify_training_inputs, resolve_tokenizer
from arabic_commands.schema import canonical, load_capabilities, load_installations, validate_record
from arabic_commands.validate_data import read_jsonl, validate_challenge, validate_generated, validate_rows

ROOT = Path(__file__).resolve().parents[1]


def test_equivalent_structures_never_cross_splits():
    assert structural_key('{polite} {verb} {level_word} {device} في {room}') == structural_key('{verb} {device} {connector} {room}')
    seen = {}
    for split, group in assign_families(families(ROOT), 2026).items():
        for family in group:
            assert seen.setdefault(family['structural_family'], split) == split


def test_active_dataset_and_tokenizer_contract():
    cfg = yaml.safe_load((ROOT / 'configs/base.yaml').read_text())
    verify_training_inputs(ROOT, cfg)
    meta = json.loads((ROOT / 'artifacts/tokenizer_metadata.json').read_text(encoding='utf-8'))
    assert meta['fit_split'] == 'train'
    assert all(s['unknown_tokens'] == 0 and s['length_max'] <= 48 for s in meta['splits'].values())


def test_schema_checks_capabilities_before_installation():
    caps = load_capabilities(ROOT / 'configs/devices.yaml')
    assert validate_record(canonical('OK', 'SET', 'AC', 'KITCHEN', 5), {}, caps).reason == 'OUT_OF_RANGE'
    assert validate_record(canonical('OK', 'INCREASE', 'BELL', 'ROOM1'), {}, caps).reason == 'UNSUPPORTED_CAPABILITY'
    assert validate_record(canonical('OK', 'SET', 'AC', 'KITCHEN', 24), {}, caps).reason == 'NOT_INSTALLED'


@pytest.mark.parametrize('mutation', ['invalid_target', 'structure_leak', 'wrong_number'])
def test_validator_rejects_corrupted_rows(mutation):
    cfg = yaml.safe_load((ROOT / 'configs/base.yaml').read_text())
    rows = {s: read_jsonl(ROOT / f'data/generated/{s}.jsonl') for s in ('train', 'val', 'test')}
    if mutation == 'invalid_target':
        row = next(r for r in rows['train'] if r['target']['status'] != 'OK')
        row['target']['number'] = 24
    elif mutation == 'structure_leak':
        rows['val'][0]['structural_family'] = rows['train'][0]['structural_family']
    else:
        row = next(r for r in rows['train'] if r['target']['action'] == 'SET' and r['target']['device'] == 'AC')
        row['target']['number'] = 99
    with pytest.raises(ValueError):
        validate_rows(rows, cfg, load_installations(ROOT / 'configs/devices.yaml'), load_capabilities(ROOT / 'configs/devices.yaml'))


def test_smoke_generation_is_deterministic_and_valid(tmp_path):
    for folder in ('configs', 'data/definitions', 'data/challenge'):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    cfg = yaml.safe_load((ROOT / 'configs/smoke.yaml').read_text())
    first = generate(tmp_path, cfg)
    validate_generated(tmp_path, cfg)
    validate_challenge(tmp_path)
    second = generate(tmp_path, cfg)
    assert first['sha256'] == second['sha256']


def test_old_checkpoint_resolves_only_matching_tokenizer(tmp_path):
    import hashlib
    payload = b'{"old":"tokenizer"}'
    digest = hashlib.sha256(payload).hexdigest()
    folder = tmp_path / 'artifacts/tokenizer_snapshots'
    folder.mkdir(parents=True)
    snapshot = folder / f'{digest}.json'
    snapshot.write_bytes(payload)
    assert resolve_tokenizer(tmp_path, tmp_path / 'run/best.pt', digest) == snapshot
    with pytest.raises(ValueError, match='No tokenizer'):
        resolve_tokenizer(tmp_path, tmp_path / 'run/best.pt', 'wrong')
