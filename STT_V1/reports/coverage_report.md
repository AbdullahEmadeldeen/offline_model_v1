# Egyptian Arabic STT Final Dataset — Coverage & Integrity Report

- **Speech Prompts:** 1400
- **VAD Non-Speech Prompts:** 16
- **CTC Alphabet Classes (incl. `<blank>` & space):** 38
- **Standalone `في` / Without Standalone `في`:** 253 / 1147

## 1. Bucket Balance (Target vs Actual)
| Bucket | Count | Actual % | Target |
|---|---:|---:|---:|
| `confirmations_short` | 140 | 10.0% | 140 |
| `general_egyptian` | 280 | 20.0% | 280 |
| `individual_words` | 70 | 5.0% | 70 |
| `negation_self_correction` | 140 | 10.0% | 140 |
| `numbers_timing_queries` | 140 | 10.0% | 140 |
| `routines_care_emergency` | 140 | 10.0% | 140 |
| `smart_home_commands` | 490 | 35.0% | 490 |

## 2. Splits & Leakage Audit
- **Split counts:** `{'test': 138, 'train': 1122, 'val': 140}`
- **Unseen-eval real-only counts:** `{'test': 138, 'val': 140}`
- **Split-group overlaps (train∩val / train∩test / val∩test):** `0 / 0 / 0`
- **TTS leakage on held-out eval prompts:** `0`

## 3. Vocabulary & Encoder Coverage
- **`words_to_select.json` canonical coverage:** `341 / 341` (raw: `364 / 364`)
- **Missing `words_to_select.json` entries:** `[]`
- **Encoder non-digit vocabulary coverage:** `337 / 337`
- **Missing encoder tokens:** `[]`
- **Missing `tts_tashkeel.json` tokens:** `[]`

## 4. Word Frequency & Imbalance Diagnostics
- **Unique spoken tokens:** 1385
- **Total word occurrences:** 6116
- **Min / Median / Mean / P95 / Max:** 1 / 1 / 4.42 / 13 / 265
- **Singletons (`count == 1`):** 757
- **`words_to_select` entries with `< 2` prompts:** `0` -> `[]`

## 5. Phonetic Coverage & Gaps
- **Arabic letters covered:** `36 / 36`
- **Missing Arabic letters:** `[]`

## 6. Duplicates & Spelling Consistency
- **Exact `prompt_text` duplicates:** `0`
- **Canonical `transcript` duplicates:** `0`
- **Prompt ID duplicates:** `0`
- **Unintended spelling inconsistencies (`أ/إ/ا/ة/ه/ى/ي`):** `[]`
- **Folded minimal-pair / near-duplicate groups (intentional contrasts):** `2`
