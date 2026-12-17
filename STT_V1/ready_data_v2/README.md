# EMBER · STT_V1 · ready_data_v2

This is a text-only Egyptian Arabic collection for the ESP32-S3 character CTC recognizer. Unpack at the offline_model_v1 root to create STT_V1/ready_data_v2. Keep it separate from older prompt folders. There are no audio files, weights or encoder edits.

## Recording

- Use data/all_prompts.csv or the matching JSONL. CSV files use UTF-8 with BOM for Excel. Each prompt has a stable ID derived from its exact text. Use the ID to join future recordings.
- Read prompt_text naturally. Keep transcript as the expected clean text, including Egyptian number words. Do not read field names or add a wake word. Use actual_transcript in recordings.csv for what was really said. Review discrepancies, pronunciation and duration before approving any clip. Repeat or relabel a mismatch explicitly.
- Aim for 16 kHz, mono PCM16, at most five seconds. A short word may take much less time. The duration column estimates time from letter count and word boundaries. It is a review aid. Measure actual speech before training.
- Review reports/manual_review.csv first. All 3,000 texts are pending. Literal fixed spelling takes precedence over the usual spelling map. Confirm «انا داخل نام» with the app owner before collecting it. In natural Egyptian speech «انا داخل أنام» is common. It was not added as a second label.
- TTS hints are optional and partial. Some words retain their original spelling. Preview every voice and check numbers, stress and dialect by listening. Only training rows permit synthetic speech. Do not train on the diacritized field.
- The 30 everyday rows with subset repair probe corrections or negation. Assess dropped words separately. The corpus covers single home actions. It does not establish recognition of compound requests.

## Split and recording policy

The 2,986 general prompts have fixed text splits. Routine and care each have one row per trigger, with split fixed. Assign each real speaker to just one of train, validation or test before recording. For fixed phrases, use the same prompt ID for new recordings by independent speakers across these partitions. Keep fixed-phrase scores separate from novel-text scores. Evaluate care replies only in the relevant conversation state.

Append a row per take to data/recordings.csv. Use a unique recording_id, exact prompt_id, speaker_id, session_id, source, audio_path, lowercase SHA-256 of the audio, split and review_status. For a derived file set parent_recording_id and root_recording_id and inherit the source split. Use source real for original human audio. Use source tts for synthesis and a stable voice identity. Reserve validation and test for original held-out humans. The metadata audit checks recorded IDs and supplied hashes. It cannot verify identity, listen to clips or establish speaker separation without actual data.

## Rebuild in a clean working copy

Use Python 3.10 or newer, ideally the original Python 3.15.2 for byte comparisons. The standard workflow has no third-party dependencies.

```powershell
python scripts/generate_dataset.py
python scripts/validate_dataset.py
```

Generation refreshes the CSV and JSONL manifests, assigns splits and writes reports. To repartition an existing master CSV, run `python scripts/split_dataset.py`. Preserve the original seed and manifests once collection starts. These commands replace generated text outputs and reports. They never replace an existing recordings.csv. Make edits in config/phrases.txt and config/dataset_config.yaml before generation. The YAML file uses JSON-compatible syntax. Change counts by category, device weights, seed, ratios or duration settings. The finite authored pools limit increases to non-home categories. Extend a pool before raising its count beyond capacity. The fixed lists must stay unchanged for this experiment. Infeasible quotas or missing core coverage require review.

The snapshot in config/vocabulary.json includes file digests, installed rooms, capabilities, core words, project spelling aliases, lexicon, source counts and BPE metadata. The optional script snapshot_project.py accepts the path to offline_model_v1 as its only argument. It needs PyYAML and refreshes the reference files from a local checkout. Avoid refreshing for a frozen collection.

## Reading the audit

- Room and action columns are generation metadata. The only CTC target is transcript. The Encoder handles interpretation. No external number parser or command execution is included.
- The mock_installed scope matches the project device and room matrix. no_room omits a room. extra_context covers unknown, generic or descriptive locations. transcript_only includes numbers, anchors, ordinary speech and fixed triggers. None of the scopes predicts the trained model's response.
- The 198 canonical core words use the three generated Encoder partitions restricted to OK examples. Strip punctuation and diacritics, apply the project token aliases for counting and omit detached clitics. Distinct letters remain intact in the training labels. Multiword entries in the 364-item list use contiguous token matches. Numeric symbols and BPE fragments do not count as recording words.
- Text grouping collapses project spelling aliases, selected TV and AC variants, common clitics, courtesy phrases and related verb forms. It also links shared single-character deletion keys on strings of at least 12 characters. Connected groups stay in one partition. This heuristic cannot guarantee every paraphrase was detected. Different settings, actions and rooms may share words across splits.
- In template names v is a verb, t a request verb, l a verb with a beneficiary suffix, o an object with any setting, r a room and p a verb with a pronoun. Authored examples are grouped by action for frequency reporting. Run the validator after any edit and consult reports/coverage_report.json for the full statistics and omission reasons.
