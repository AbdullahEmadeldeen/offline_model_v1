"""Audit an exported encoder and its INT8 weight simulation without an ESP build."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from export_esp_idf import ROOT, _sha256, _quantize_rows, quantized_reference, validate_export_inputs
from arabic_commands.datasets import read_jsonl
from arabic_commands.evaluation import score_rows
from arabic_commands.inference import load_run
from arabic_commands.schema import ACTIONS, DEVICES, ROOMS, NUMBERS, STATUSES, canonical, load_capabilities, load_installations
from arabic_commands.tokenizer import encode


def verify_weight_arrays(path, model):
    """Read back every emitted FP32/INT8 coefficient, including scales and biases."""
    source = path.read_text(encoding='utf-8')
    arrays = {name: np.fromstring(body.replace('{', '').replace('}', '').replace('f', ''), sep=',')
              for name, body in re.findall(r'const (?:float|int8_t) (g_[wbs]_\w+)\[[^;=]+?=\s*\{(.*?)\};', source, re.S)}
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    expected = {}
    def matrix(name, values):
        expected[f'g_w_{name}_f32'] = values
        flat_rows = values.reshape(-1, values.shape[-1])
        qi, scales = _quantize_rows(flat_rows)
        expected[f'g_w_{name}_i8'] = qi
        expected[f'g_s_{name}'] = scales
    matrix('tokens', state['tokens.weight'])
    matrix('positions', state['positions.weight'])
    for label, suffix in [('in_proj', 'self_attn.in_proj'), ('out_proj', 'self_attn.out_proj'),
                          ('lin1', 'linear1'), ('lin2', 'linear2')]:
        separator = '_' if label == 'in_proj' else '.'
        for kind in ['weight', 'bias']:
            values = np.stack([state[f'blocks.layers.{i}.{suffix}{separator}{kind}']
                               for i in range(len(model.blocks.layers))])
            if kind == 'weight':
                matrix(label, values)
            else:
                expected[f'g_b_{label}'] = values
    for norm in ['norm1', 'norm2']:
        for prefix, kind in [('w', 'weight'), ('b', 'bias')]:
            expected[f'g_{prefix}_{norm}'] = np.stack([state[f'blocks.layers.{i}.{norm}.{kind}']
                                                       for i in range(len(model.blocks.layers))])
    for i in range(len(model.heads)):
        matrix(f'head{i}', state[f'heads.{i}.weight'])
        expected[f'g_b_head{i}'] = state[f'heads.{i}.bias']
    assert set(arrays) == set(expected), 'Missing or unexpected exported weight arrays'
    for name, values in expected.items():
        np.testing.assert_array_equal(arrays[name].astype(values.dtype), values.reshape(-1), err_msg=name)
    return len(expected)


@torch.no_grad()
def predictions(model, tokenizer, rows, maximum):
    records = []
    for start in range(0, len(rows), 32):
        tokens = [encode(tokenizer, row['text'], maximum)[0] for row in rows[start:start + 32]]
        ids = torch.full((len(tokens), max(map(len, tokens))), tokenizer.token_to_id('[PAD]'), dtype=torch.long)
        for i, values in enumerate(tokens):
            ids[i, :len(values)] = torch.tensor(values)
        heads = model(ids)
        indexes = torch.stack([h.argmax(-1) for h in heads], dim=1).tolist()
        for status, action, device, room, number in indexes:
            records.append(canonical(STATUSES[status]) if status else canonical(
                'OK', (*ACTIONS, None)[action], (*DEVICES, None)[device],
                (*ROOMS, None)[room], (*NUMBERS, None)[number]))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', type=Path, default=ROOT / 'deployment')
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.deployment / 'export_manifest.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / 'artifacts/runs' / manifest['run'] / 'best.pt'
    assert _sha256(checkpoint) == manifest['checkpoint_sha256'], 'Checkpoint changed after export'
    for filename, digest in manifest['files_sha256'].items():
        assert _sha256(args.deployment / filename) == digest, f'Exported file changed: {filename}'
    model, tokenizer, state = load_run(ROOT, checkpoint)
    validate_export_inputs(ROOT, state)
    array_count = verify_weight_arrays(args.deployment / 'components/arabic_cmd/src/arabic_cmd_weights.c', model)
    quant = quantized_reference(model)
    devices = ROOT / 'configs/devices.yaml'
    installations, capabilities = load_installations(devices), load_capabilities(devices)
    result = {'run': manifest['run'], 'checkpoint_sha256': manifest['checkpoint_sha256'],
              'method': 'PyTorch FP32 versus exported row-wise INT8 weight simulation; FP32 activations; no confidence gate',
              'c_runtime_parity': 'Not run: requires a host C compiler or device self-test',
              'esp_build': 'Not run', 'verified_c_weight_arrays': array_count, 'sets': {}}
    paths = [ROOT / 'data/generated/test.jsonl', ROOT / 'data/challenge/dev_challenge.jsonl',
             ROOT / 'data/challenge/coverage_challenge.jsonl']
    for path in paths:
        rows = read_jsonl(path)
        fp = predictions(model, tokenizer, rows, state['max_input_tokens'])
        qi = predictions(quant, tokenizer, rows, state['max_input_tokens'])
        entry = {'data_sha256': _sha256(path), 'count': len(rows),
                 'fp32': score_rows(rows, fp, installations, capabilities),
                 'int8_simulation': score_rows(rows, qi, installations, capabilities),
                 'changed_predictions': [{'id': r['id'], 'text': r['text'], 'gold': r['target'], 'fp32': f, 'int8': q}
                                         for r, f, q in zip(rows, fp, qi) if f != q]}
        result['sets'][path.stem] = entry
        print(json.dumps({'set': path.stem, 'count': len(rows),
                          'fp32_exact': entry['fp32']['metrics']['exact']['rate'],
                          'int8_exact': entry['int8_simulation']['metrics']['exact']['rate'],
                          'changed': len(entry['changed_predictions'])}), flush=True)
    destination = args.deployment / 'golden/export_validation.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
