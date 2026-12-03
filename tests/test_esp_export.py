"""Regression checks for deployment provenance and weight quantization."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('esp_export', Path(__file__).resolve().parents[1] / 'scripts/export_esp_idf.py')
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


@pytest.fixture
def inputs(tmp_path):
    for folder in ['data/generated', 'configs', 'artifacts']:
        (tmp_path / folder).mkdir(parents=True)
    for name in ['train', 'val', 'test']:
        (tmp_path / f'data/generated/{name}.jsonl').write_text('{}\n')
    (tmp_path / 'configs/devices.yaml').write_text('installed: {}\n')
    (tmp_path / 'artifacts/tokenizer.json').write_text('{}')
    manifest = {'sha256': {s: export._sha256(tmp_path / f'data/generated/{s}.jsonl') for s in ['train', 'val', 'test']},
                'sources_sha256': {'configs/devices.yaml': export._sha256(tmp_path / 'configs/devices.yaml')}}
    path = tmp_path / 'data/generated/manifest.json'
    path.write_text(json.dumps(manifest))
    state = {'data_manifest_hash': export._sha256(path),
             'tokenizer_hash': export.tokenizer_hash(tmp_path / 'artifacts/tokenizer.json'),
             'label_maps': export.label_maps(), 'head_sizes': export.HEAD_SIZES}
    return tmp_path, state


def test_matching_export_inputs(inputs):
    root, state = inputs
    export.validate_export_inputs(root, state)


@pytest.mark.parametrize('file', ['data/generated/val.jsonl', 'configs/devices.yaml', 'artifacts/tokenizer.json'])
def test_changed_inputs_are_rejected(inputs, file):
    root, state = inputs
    (root / file).write_text('changed')
    with pytest.raises(ValueError):
        export.validate_export_inputs(root, state)


def test_old_manifest_and_reordered_labels_are_rejected(inputs):
    root, state = inputs
    with pytest.raises(ValueError, match='manifest'):
        export.validate_export_inputs(root, {**state, 'data_manifest_hash': 'old'})
    state['label_maps']['action'].reverse()
    with pytest.raises(ValueError, match='labels'):
        export.validate_export_inputs(root, state)


def test_row_quantization_zero_and_error_bound():
    values = np.array([[0., 0., 0.], [-2., .35, 1.]], dtype=np.float32)
    qi, scales = export._quantize_rows(values)
    assert np.isfinite(scales).all()
    assert (qi[0] == 0).all()
    assert qi[1, 0] == -127
    assert np.all(np.abs(qi.astype(np.float32) * scales[:, None] - values) <= scales[:, None] / 2 + 1e-6)
