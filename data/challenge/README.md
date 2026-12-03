# Challenge protocol

All current fixtures are Codex-authored, pending human review. The two original 80-row files are retained unchanged. The former final set has already been inspected and evaluated, so it is historical rather than unseen.

`coverage_challenge.jsonl` is a development coverage suite, not an independent final benchmark. It exercises all supported device/value combinations in digit and word forms, relative changes, on/off commands, negative categories and invalid values. Its builder reads no predictions or generated training rows. The main generator excludes normalized text from every challenge JSONL file.

For a new final benchmark, collect fresh utterances from independent speakers after freezing development decisions. Review the five fields (`status, action, device, room, number`) using the README contract, including ambiguous AC relative commands. Record `source: "human-authored"`, stable IDs and a category; retain a separate human review record. Use at least 30 examples per action and negative subtype, with all devices, numbered rooms, numeric boundaries and actual STT outputs represented. Do not fit thresholds or select checkpoints on that final set.

Held-out positive combinations are FAN/BEDROOM, AC/LIVING_ROOM and TV/ROOM1. Label known-but-uninstalled pairs semantically OK; execution is a separate validation step. Never claim automatic structural checks replace native-speaker semantic review.

After adding any challenge cases, regenerate and validate the dataset and tokenizer before training. Do not modify the historical final fixtures to improve reported scores.
