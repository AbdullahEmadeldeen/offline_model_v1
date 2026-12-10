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
| data/definitions | Editable sentence templates and authored examples |
| data/generated | Reproducible draft CSV, JSONL and alphabet |
| data/reviewed | Human-reviewed copies; never overwritten by generation |
| data/recordings.csv | Manifest header for future real recordings and TTS |
| notebooks | Main interactive workflow |
| src | Shared preparation functions |
| scripts | Optional CLI wrappers |
| reports | Counts, source hashes, missing entries and new words |
| tests | Data integrity and meaning-preservation checks |
| artifacts | Reserved for future checkpoints and TFLite exports |

The current draft contains 3491 unique normalized prompts. The original
364 vocabulary entries map through explicit spelling aliases to 341 canonical
entries, all now represented in context. Raw-to-canonical mappings, new words and
per-entry frequencies are reported in `reports/data_audit.json`. Coverage is not
an accuracy claim and does not imply enough audio or balanced training data.
Numeric templates are currently a large part of this review pool; do not synthesize
the whole pool before reviewing category balance and real-user phrasing.

Device/room bindings replace unrestricted Cartesian products. BELL, numbered
rooms, all supported levels and AC temperatures, verbs and object pronouns are
included. Binding defaults derive from the mock installation matrix; they are not
STT validity rules. Unsupported/incomplete utterances still have literal transcripts.
`prompt_text` is the proposed reading, `transcript` its canonical spelling. Actual
recordings must be transcribed/reviewed against audio, not assumed to match prompts.
See `data/definitions/orthography.json` for explicit aliases; no global ya/ha folding
or substitution between pronounced lexical variants is used.

Use mixed real Egyptian speech and supplemental TTS for training. Validation and
test must be real-only, speaker-disjoint, with separately authored utterances too.
See `data/README.md` for transcription and recording requirements.

## Model direction

Confirmed family: six-block temporal Depthwise Separable CNN + character CTC.
Planned path: TensorFlow/Keras training in notebooks, INT8 TFLite export, then
TensorFlow Lite Micro on ESP32-S3. Operator compatibility and memory/latency must
be validated on hardware. No TensorFlow model/export has been implemented yet.
`src/model.py` and `scripts/check_model.py` are the earlier three-block PyTorch
prototype only; the data notebook does not import them. They are not the agreed
training/deployment implementation.

## Verification

Run `python -m unittest discover -s STT_V1/tests -v` from repository root.
The draft alphabet currently has 36 classes including space and blank; freeze
spelling conventions before training. Unknown transcript characters must later
be flagged, never silently discarded.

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
