# Egyptian Arabic STT v2 Dataset — Coverage & Integrity Report

- **Total Speech Prompts:** 3200
- **Splits (80/10/10):** train=2560 (`tts_allowed=True`), val=320 (real-only), test=320 (real-only)
- **Audio-Ready TTS File:** `STT_V1/NAMMA_colab/data/prompts_full.jsonl` (2560 diacritized prompts)
- **Unique Spoken Tokens:** 373 (Total occurrences: 18670)
- **Word Frequency Min / Median / Max:** 10 / 12 / 2043 (Singletons: 0, Tokens < 10: 0)
- **Target Encoder Non-Digit Coverage:** 285 / 285 (100%)

## Bucket Distribution
| Bucket | Count | Share |
|---|---:|---:|
| `smart_home_commands` | 2240 | 70.0% |
| `routines_care_emergency` | 480 | 15.0% |
| `confirmations_short` | 320 | 10.0% |
| `negation_self_correction` | 160 | 5.0% |

## Routines, Care & Emergency Families
| Family | Prompts |
|---|---:|
| `care_akhadt_eldawa` | 24 |
| `care_ana_tamam` | 24 |
| `care_kwayes` | 24 |
| `care_tamam` | 24 |
| `care_tamam_akhadt_eldawa` | 27 |
| `emergency_help` | 54 |
| `routine_going_down` | 34 |
| `routine_going_out` | 30 |
| `routine_going_sleep` | 35 |
| `routine_going_study` | 35 |
| `routine_going_work` | 34 |
| `routine_good_evening` | 35 |
| `routine_good_morning` | 35 |
| `routine_returned` | 33 |
| `routine_woke_up` | 32 |
