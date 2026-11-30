# Frozen challenge protocol

These examples are **Codex-authored, pending human review**. They are not evidence of real-user accuracy. The dev set may inform error analysis. Keep `final_challenge.jsonl` sealed until all model and threshold decisions are fixed, then evaluate it once. Never edit final cases after seeing results. The held-out installed pairs are FAN/BEDROOM and AC/LIVING_ROOM; each component still occurs in training.

To add real cases, ask consenting speakers to write one immediate Arabic command or non-command per line. Label each with the priority table in the project README, recording the four-field target, category, `source: "human-authored"`, and a new stable ID. Append only to `human_authored.jsonl`; do not mix cases into model training or threshold fitting. Review privacy and remove names or personal details before sharing. Run `python scripts/generate_dataset.py --config smoke` to validate fixed challenges after synthetic generation.
