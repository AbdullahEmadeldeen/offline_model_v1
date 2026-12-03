# Arabic smart-home command encoder — v1.2

This branch supports the **encoder only**: three Transformer blocks, 192-dimensional embeddings, six attention heads, five output heads. Legacy decoder scripts and notebook 03 are disabled for this schema.

## Prepare data without model training

```powershell
python scripts/generate_dataset.py --config base
python scripts/train_tokenizer.py --config base
python -m pytest -q -p no:cacheprovider
```

The tokenizer command fits BPE vocabulary only; it does not train the encoder. Notebook 01 performs the same preparation. Notebook 02 and `scripts/train_encoder.py` explicitly train the encoder when you choose to run them. `scripts/smoke_test.py` defaults to data-only; `--train-model` explicitly opts into model training. Smoke preparation replaces the active dataset/tokenizer with the smoke version, after archiving the previous version. Regenerate base data and tokenizer before base training.

Base contains **12,000** rows; smoke contains **2,000** to accommodate the expanded coverage guarantees. Both use 70% train / 15% validation / 15% test, with 30% negative examples.

## Output contract

Every target has exactly `status, action, device, room, number`. Non-OK targets have null action/device/room/number.

| Field | Values |
|---|---|
| Status | OK, CLARIFY, UNSUPPORTED |
| Action | TURN_ON, TURN_OFF, SET, INCREASE, DECREASE |
| Device | LIGHT, FAN, AC, TV, BELL |
| Room | LIVING_ROOM, BEDROOM, KIDS_ROOM, KITCHEN, BATHROOM, ROOM1–ROOM4 |
| Number | 1–10 for light/fan/TV levels; 16–30 for AC temperature; otherwise null |

BELL supports ON/OFF only. INCREASE/DECREASE have no numeric amount. TV numeric/relative commands refer to volume, not channels. AC relative commands explicitly name temperature; bare `علي التكييف` / `وطي التكييف` are CLARIFY because temperature versus cooling strength is ambiguous.

`الصالون` remains deliberately unmapped (CLARIFY), pending the household's room mapping. Known but uninstalled device/room pairs keep their semantic OK label; the installation validator rejects execution. Capabilities are checked even for uninstalled devices. The installation matrix in `configs/devices.yaml` is a mock assumption, not a household survey.

Priority for unsupported or incomplete input:

1. Negation, status questions, multiple commands/targets, or timing/scheduling: UNSUPPORTED.
2. Unsupported capabilities, percentages, fractional/negative/out-of-range settings, unknown device/room, unrelated text: UNSUPPORTED.
3. Missing required slots or ambiguous references/AC relative commands: CLARIFY.
4. One supported immediate command with known device/room and a valid value when required: OK.

Supported brightness/temperature/volume settings and relative changes are **not** automatically unsupported. Example: `خلي التكييف في اوضة 1 على اربعة وعشرين` → OK / SET / AC / ROOM1 / 24.

## Generation and integrity

Definitions live under `data/definitions/`; the generator is `src/arabic_commands/generate_data.py`. Generation is deterministic for a fixed seed and source revision.

- Structural families, including optional polite/level wording and equivalent location phrasing, are allocated before expansion. Related ON/OFF or relative-action siblings stay in one split.
- All generated and challenge sentences are disjoint after normalization. Contradictory normalized labels stop generation.
- Training reserves FAN/BEDROOM, AC/LIVING_ROOM and TV/ROOM1 positive pairs for compositional evaluation.
- Every split covers every supported device/value in both digits and Arabic number words, plus systematic invalid boundaries in both forms.
- Base additionally covers each supported action/device/room combination except reserved training pairs.
- Negative subtype minimums are enforced before sampling; SET sampling balances device/value combinations rather than heavily under-sampling individual AC temperatures.
- Explicit negative verb forms replace mechanical, malformed conjugation. Device-aware verb choices and grammatical agreement reduce unnatural examples.
- Training-only spelling augmentation is retained. The normalizer intentionally keeps `علي` and `على` distinct.
- Generation validates in memory before writing. The manifest records data hashes, generation config, source hashes, word counts, structural families and label distributions.

Synthetic labels still require native-speaker review; validation cannot prove linguistic correctness for every sentence.

## Tokenizer, checkpoints and provenance

BPE is fitted on **training text only**, with a maximum vocabulary size of 1,024 and a 48-token input limit including BOS/EOS. Actual vocabulary size is data-dependent; BPE tokens are not unique words. `artifacts/tokenizer_metadata.json` reports per-split words, unseen words, token lengths, unknown tokens and the training-file hash.

Previous active datasets/tokenizers are archived under `artifacts/data_snapshots/` and `artifacts/tokenizer_snapshots/`. New encoder runs save their tokenizer and data manifest beside the checkpoint. Inference resolves only a tokenizer whose SHA-256 matches the checkpoint, including archived tokenizers for historical runs. Export uses that resolved tokenizer.

Training preflight rejects stale data sources, inconsistent config/splits and a tokenizer fitted on another training split. Changing data requires rebuilding the tokenizer and later retraining the encoder; old model weights do not acquire the new behavior automatically. Existing deployment weights are historical until explicitly re-exported from a newly trained model.

## Evaluation and challenge protocol

`dev_challenge.jsonl` and `final_challenge.jsonl` are preserved historical fixtures. The existing final set has already been inspected/evaluated and is **not unseen**. Evaluating it requires `--allow-historical-final`.

`coverage_challenge.jsonl` adds development-only numeric, relative-action, ON/OFF and negative coverage using separately specified sentence forms. It is synthetic, pending human review, and **not a replacement independent final benchmark**. Rebuild it with `scripts/build_coverage_challenge.py` before regenerating data so exclusions remain valid.

A valid new final benchmark requires fresh independently authored utterances and reviewed labels, collected after development decisions. Do not copy challenge sentences into training or claim model improvement from data checks alone. See `data/challenge/README.md`.

```powershell
python scripts/evaluate_models.py artifacts/runs/<encoder-run>/best.pt --set coverage_challenge
python scripts/export_models.py artifacts/runs/<encoder-run>/best.pt
```

Reports are keyed by evaluation-file hash, preserve old results, and include exact accuracy by action/device/room/negative category plus SET-only number accuracy. Gate fitting requires the checkpoint's original dataset revision; model probabilities are not calibrated confidence. Existing reports describe old data/models and do not measure the revised pipeline. Desktop latency and memory estimates are not ESP32 measurements.

No project code here sends commands to hardware.
