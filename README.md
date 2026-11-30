# Arabic ON/OFF command models — offline pilot

**Nothing in this repository has been executed or verified.** Nothing has been executed; all code is unverified until the user runs the first-run checklist.

This is a laptop-only PyTorch research comparison of a tiny classification encoder and a tiny autoregressive decoder for Egyptian Arabic smart-home text. It does not include speech, networking, firmware, board control, or any hardware command path. The eventual target is an ESP32-S3 N16R8 with SD card, but no embedded runtime or export format has been validated.

## First-run checklist

From this folder, with Python 3.10 or newer:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[notebooks,test]"
pytest -q
python scripts/smoke_test.py
python -m jupyter notebook
```

On Linux, activate with `source .venv/bin/activate`. Installing `torch`, `tokenizers`, `pyyaml`, `numpy`, `pandas`, `matplotlib`, `jupyter`, `nbformat`, and `pytest` needs network access once. Select the `.venv` Python kernel in Jupyter. Open notebooks in order: [01 dataset and tokenizer](notebooks/01_dataset_and_tokenizer.ipynb), [02 encoder](notebooks/02_train_encoder.ipynb), [03 decoder](notebooks/03_train_decoder.ipynb), [04 compare and try commands](notebooks/04_compare_and_try_commands.ipynb). Their `mode = 'smoke'` cells keep the first run small; switch to `base` for the pilot. Running the smoke script writes generated data and a tokenizer; notebook 01 regenerates both with the chosen configuration. Keep checkpoints paired with the tokenizer and data manifest that created them.

CLI equivalents, in order:

```powershell
python scripts/generate_dataset.py --config smoke
python scripts/train_tokenizer.py --config smoke
python scripts/train_encoder.py --config smoke
python scripts/train_decoder.py --config smoke
python scripts/evaluate_models.py artifacts/runs/<encoder-run>/best.pt artifacts/runs/<decoder-run>/best.pt --set test
python scripts/predict.py artifacts/runs/<encoder-run>/best.pt "شغل نور المطبخ"
python scripts/export_models.py artifacts/runs/<encoder-run>/best.pt artifacts/runs/<decoder-run>/best.pt
```

Replace `<encoder-run>` and `<decoder-run>` with actual run folder names. Training creates unique run directories, never overwriting earlier checkpoints. Do not use a `base` checkpoint with a tokenizer regenerated in `smoke` mode; checkpoint loading checks the tokenizer hash. Scripts use `pathlib`; DataLoader defaults to zero workers for Windows and Linux. Notebooks locate the project root by walking upward to `pyproject.toml` and add `src` to the import path.

## Task and labels

The canonical record has **exactly four fields**: `status`, `action`, `device`, `room`. Status is `OK`, `CLARIFY`, or `UNSUPPORTED`. On any non-OK record the other three fields are null. Supported actions are only `TURN_ON` and `TURN_OFF`; devices are `LIGHT`, `FAN`, `AC`; rooms are `LIVING_ROOM`, `BEDROOM`, `KIDS_ROOM`, `KITCHEN`, `BATHROOM`.

First matching row wins:

| Priority | Situation | Status |
|---|---|---|
| 1 | Negation | UNSUPPORTED |
| 2 | Question or status query | UNSUPPORTED |
| 3 | Multiple commands or targets | UNSUPPORTED |
| 4 | Timing, delay, duration, schedule | UNSUPPORTED |
| 5 | Brightness, percent, temperature, numeric setting, relative change, other capability | UNSUPPORTED |
| 6 | Unrelated text, unknown device or room | UNSUPPORTED |
| 7 | ON/OFF intent with missing device/room, generic room, or unmapped الصالون | CLARIFY |
| 8 | ON/OFF intent, known device and known room | OK |

Examples: `شغل نور المطبخ` → `OK/TURN_ON/LIGHT/KITCHEN`; `ممكن تطفي المروحة في أوضة الأطفال` → `OK/TURN_OFF/FAN/KIDS_ROOM`; `افتح النور`, `شغل نور الأوضة`, and `شغل نور الصالون` → `CLARIFY`; `خلي إضاءة الصالة على خمسين في المية` and `شغل نور المكتب` → `UNSUPPORTED`. No number parser or numeric field exists. `على` and `علي` remain distinct under normalization. `و` alone is never a multiple-command detector.

`configs/devices.yaml` is a **mock installation assumption**, not a surveyed household. LIGHT is installed in all five rooms; FAN in living, bedroom, kids; AC in living, bedroom. Models predict the semantic command even for a known but uninstalled pair. The validator marks such predictions non-executable as `NOT_INSTALLED`. For example, `شغل مروحة المطبخ` has an OK semantic target and is non-executable. `الصالون` stays unmapped pending household mapping.

## Data and challenge protocol

The pilot targets roughly 4,000 unique synthetic rows; smoke targets 480. The generator assigns template families to train, validation, and test before expansion, reserves installed FAN/BEDROOM and AC/LIVING_ROOM from training for the compositional challenge, and rejects normalized duplicates. Training noise uses alef/hamza or spacing changes; the challenge noise uses spelling variants, omitted prepositions, and punctuation instead. Data rows, hashes, distributions, and a CSV preview appear under `data/generated/`. The split test is a sanity check. Synthetic accuracy does not prove real-user accuracy. Challenge files are Codex-authored and pending human review. The dev challenge may be inspected; seal the final challenge until model selection and threshold fitting are fixed, then evaluate it once. Neither challenge set enters training, checkpoint selection, or threshold fitting. See [challenge instructions](data/challenge/README.md) for adding real utterances.

## Models, comparison, and artifacts

Both candidates use the same locally trained BPE input tokenizer, trained on normalized train text only. Literal user text such as `<OK>` cannot become an output control ID because grammar IDs live beyond the BPE vocabulary. Maximum input is 48 tokens; overflow raises an error. Encoder: two Transformer blocks, masked mean pooling, four heads; non-OK field heads do not contribute loss. Decoder: two causal blocks and tied weights; it sees input, separator, then grammar tokens. Input and padding positions have no target loss. Its constrained greedy generation recomputes the prefix each token (no KV cache), with an eight-token output limit. The validator checks schema, nulls, enums and mock installation before any prediction is executable. Scores used for an optional validation-only gate are raw model scores, **not calibrated confidence**.

`scripts/evaluate_models.py` writes per-run JSON under `reports/<run-id>/`. It reports exact record and field accuracy, executability, false execution, wrong-command execution, rejection, sequence validity, Wilson intervals, and grouped errors for identical frozen IDs. Compare three seeds per model in base mode and one seed in smoke. Avoid choosing by loss alone. Benchmark code in `evaluation.py` is a desktop batch-one method with a preloaded checkpoint; any measured latency must state device, threads, sample count, and GPU synchronization. Memory is reported only if measured; int8 byte counts are estimates, not deployment proof.

`scripts/export_models.py` writes PyTorch checkpoints, a versioned tensor manifest, tokenizer, labels, normalization details, and golden float-reference predictions under each run's `export-v1/`. See [deployment notes](reports/deployment_notes.md) for unresolved ESP requirements. Do not treat a desktop export as an ESP32 or TFLite Micro model.

## Limitations and next steps

Labels and challenge sentences need native-speaker review. The synthetic templates cannot establish real-world generalization. The mock manifest must be replaced by an actual installation map. Check model failures on independent language, STT noise, ambiguity, held-out compositions, and wrong-command execution before any embedded work. Keep `final_challenge.jsonl` untouched after the single final evaluation. No code in this project sends commands to hardware.
