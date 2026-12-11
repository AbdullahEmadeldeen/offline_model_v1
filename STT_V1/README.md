# STT V1 - Egyptian Arabic transcription

Branch: STT_v1. STT transcribes what was spoken; the existing encoder decides
command validity. Preserve missing slots, negations, questions and unsupported
requests. Never insert words to repair an utterance.

## Current entry point

Open `notebooks/01_prepare_stt_data.ipynb` and run its cells in order.
It displays editable templates, generated examples, category counts, the balance
of prompts with/without the standalone word `في`, and vocabulary coverage.
Its final code cell saves draft outputs. It never generates audio or trains models.
The optional CLI is `python STT_V1/scripts/prepare_data.py` from repository root.

## Layout

| Folder | Purpose |
|---|---|
| configs | Editable data settings |
| data/definitions | Editable sentence templates, authored examples, VAD items and immutable ID registry |
| data/generated | Reproducible balanced CSV/JSONL prompts, VAD set and character alphabet |
| data/reviewed | Human-reviewed copies; never overwritten by generation |
| data/auxiliary | Separated encoder-only noisy variants (`encoder_noisy_variants.jsonl`), excluded from STT training |
| data/recordings.csv | Manifest header for future real recordings and TTS |
| notebooks | Main interactive workflow |
| src | Preparation, split/leakage checks, raw-preserving preprocessing, train-only augmentation and STT metrics |
| scripts | Optional CLI wrappers |
| reports | Coverage summary markdown, data audit JSON, source hashes, missing checks and leakage checks |
| tests | Data integrity, split/leakage, preprocessing/augmentation, metrics and meaning-preservation checks |
| artifacts | Reserved for future checkpoints and TFLite exports |

The corpus contains **1,400 unique balanced speech prompts** plus **16 dedicated VAD silence/background/non-speech items** (`data/generated/vad_non_speech.*`):
- `35%` (`490`) Smart-home commands (including valid, multi-command, and intentionally unrealistic/unsupported edge commands)
- `20%` (`280`) General Egyptian daily conversation & spontaneous/dialect speech
- `10%` (`140`) Negation & self-correction pairs (trailing `-ش` minimal pairs & mid-utterance repairs)
- `10%` (`140`) Numbers, fractions, timing & queries (written as spoken Arabic words)
- `10%` (`140`) Routines, presence, care & emergency phrases
- `10%` (`140`) Confirmations & short phrases
- `5%` (`70`) Individual words & critical acoustic confusions

The original 364 vocabulary entries map through explicit spelling aliases (`data/definitions/orthography.json`) to 341 canonical entries, and all 341 canonical STT entries plus all 337 non-digit encoder vocabulary tokens appear >= 2 times in natural acoustic context. Every generated row keeps four distinct text columns:
- `prompt_text`: Clean Egyptian text without heavy tashkeel for human speakers.
- `tts_text`: Reviewed Egyptian diacritized text for synthetic speech generation (`train` split only when `tts_allowed=true`).
- `actual_transcript`: Verbatim expected transcription of what was spoken.
- `transcript`: Canonical CTC training target.

Existing `prompt_id` values are preserved immutably via `data/definitions/prompt_id_registry.json`. Raw-to-canonical mappings, per-token counts, phonetic coverage, duplicate checks, spelling consistency checks and split audits are written to `reports/data_audit.json` and `reports/coverage_report.md`.

Use mixed real Egyptian speech, supplemental TTS and public speech only in `train`. `val` and `test` must stay 100% real human audio, speaker-disjoint, parent-recording-disjoint and include held-out `unseen_eval` sentences (`tts_allowed=false`). `split_and_leakage.py` enforces this contract. See `data/README.md` for transcription and recording requirements.

## Model & Pipeline Direction

The dataset, 16 kHz mono PCM16 preprocessing (`audio_preprocessing.py`, raw-preserving), train-only waveform/SpecAugment augmentation (`audio_augmentation.py`) and STT-only evaluation metrics (`evaluation_metrics.py`: CER, WER, Sentence Accuracy, Negation Error Rate, Number Accuracy, Critical Word Accuracy and VAD Hallucination Rate) are modular and architecture-independent to support both DS-CNN + CTC (ESP32-S3 TFLite Micro target) and Conformer-CTC without regenerating transcripts.
`src/model.py` and `scripts/check_model.py` are the earlier three-block PyTorch prototype only; the data notebook does not import them.

## Verification

Run `python -m unittest discover -s STT_V1/tests -v` or `pytest STT_V1/tests STT_V1/recorder/tests` from repository root.
The generated character alphabet currently has 38 classes (`<blank>`, space, and 36 Arabic letters). Unknown transcript characters must always be flagged, never silently discarded.

The old `data/preparation/` files are the superseded 70-sentence pilot, retained
for reference only. Use `data/generated/` for the current drafts.

## First audio audition

Open `notebooks/02_audio_audition_and_conversion.ipynb`. It selects six contrasting
prompts for Salma and Shakir Egyptian voices via edge-tts, retaining MP3 originals
and producing mono 16 kHz PCM16 WAV copies plus per-recording JSON sidecars.
Set `INSTALL_DEPENDENCIES=True` once in a connected kernel, then `RUN_TTS=True`.
The setup here was blocked by network access to PyPI, so no speech has been
synthesized and actual ffmpeg conversion has not yet run. See
`reports/audio_setup_status.json`. Offline tests cover WAV inspection and overwrite
protection; both notebooks execute in preview mode.

Listen to all 12 audition samples before bulk generation. Sidecars stay pending,
audition-only and unassigned; do not import them directly as training-approved.
Validation/test must remain real-only. The notebook also converts existing real
audio without deleting originals. This is an initial TTS trial, not a provider
quality endorsement or proof of natural Egyptian pronunciation.

## NileTTS alternative audition

Open `notebooks/03_nile_tts_audition.ipynb` for twenty contrasting sentences.
Use a separate Python 3.11/3.12 kernel and a clean 6–15 second Egyptian reference
voice WAV. The original Edge audition remains available for comparison. The
Nile model has not been executed here; network access and a reference are needed.
All clips stay pending human review, and no STT training runs.
