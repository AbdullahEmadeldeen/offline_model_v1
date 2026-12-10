# Stage 1: mixed real and synthetic speech pilot

The user selected a mixture of real Egyptian Arabic recordings and synthetic TTS.
This stage prepares text only. No recordings have been collected or generated.

## Start here

Open `../notebooks/01_prepare_stt_data.ipynb` and run the cells in order.
Configuration is in `../configs/data_v1.json`; templates are in
`definitions/prompt_templates.json`. Optional CLI from repository root:
`python STT_V1/scripts/prepare_data.py`.

Review `generated/prompts_draft.csv` for natural Egyptian pronunciation and
consistent spellings before recording or synthesizing. The expanded sentences are
text candidates, not audio training data or complete vocabulary coverage.
`../reports/data_audit.json` reports missing entries, new words and the distribution
of sentences with/without the standalone word `في`.

Copy drafts to `reviewed/` before manual editing. Reruns overwrite only generated
outputs and the audit; they never overwrite reviewed files or recordings.csv.
The previous `preparation/` folder is superseded and must not be used for collection.

## Audio and labels

- Working audio format: WAV, mono, 16,000 Hz, signed 16-bit PCM.
- Keep original recordings separately; convert working copies if needed.
- Record connected sentences naturally, with short leading/trailing silence.
- Reject clipped, truncated, unintelligible or mismatched recordings after listening.
- One row in `recordings.csv` represents one actual recording. Do not add fake paths.
- `audio_path` is relative to this data folder; keep WAVs under `audio/`.
- `transcript` describes what was actually spoken, even if different from the prompt.
- Write numbers as spoken words, not digits. Preserve negations and every spoken word.
- Normalization uses NFKC, removes Arabic combining marks and tatweel, and collapses
  whitespace. The explicit token aliases in definitions/orthography.json additionally standardize selected spellings; no global alef/ya/ha substitution is used.
- Alphabet is provisional. Freeze spelling conventions and the character inventory
  after review, before training; unknown characters must be flagged, never discarded.

## Mixed-source protocol

- `source` is `real` or `tts`; use stable anonymized speaker IDs for people.
- For TTS, record engine/version and voice ID; use a separate speaker ID per voice.
- Listen to Egyptian pronunciation and verify every TTS transcript before approval.
- TTS is supplemental training data. Keep validation and test real-only.
- Reserve different real people for train, validation and test before collection.
  Never randomly split recordings from the same speaker across these sets.
- Keep original recordings and every augmentation in the same split; store the
  original ID in `parent_recording_id` for derived clips.
- The generated pilot prompts are train candidates. Collect independently authored
  held-out sentences as well to measure generalization beyond these templates.
- Leave `split` as `unassigned` until speaker assignments are fixed; allowed final
  values are `train`, `val`, `test`. Review status starts `pending`, then `approved`
  or `rejected`. Training must only use approved recordings.
- Trial TTS provider: edge-tts, Salma and Shakir Egyptian voices. Full real/TTS quantities are not selected. Do not infer
  that the pilot size or synthetic diversity establishes deployment accuracy.

Semantic categories help balance collection only. CTC targets are transcripts,
not action/device/room labels. Unsupported commands and negations must still be
transcribed faithfully; the downstream encoder decides whether to execute them.

Notebook 02 now provides a small TTS audition and WAV conversion. Full corpus
manifest validation and recording tools remain subsequent work. This stage does not modify or train the acoustic model or encoder.

The draft prompts now include prompt_text and transcript separately. Review proposed
transcripts against actual audio. TTS audition JSON sidecars retain provenance and
remain pending until human listening; they do not populate recordings.csv automatically.
