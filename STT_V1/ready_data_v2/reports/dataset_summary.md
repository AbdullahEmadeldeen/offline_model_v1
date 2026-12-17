# EMBER · Egyptian Arabic recording prompts

Text audit result **PASS**. All prompts await review. No audio or training is included.

| Collection | Train | Validation | Test | Fixed | All |
|---|---:|---:|---:|---:|---:|
| home | 1840 | 230 | 230 | 0 | 2300 |
| numbers | 240 | 30 | 30 | 0 | 300 |
| short | 160 | 20 | 20 | 0 | 200 |
| everyday | 148 | 19 | 19 | 0 | 186 |
| routine | 0 | 0 | 0 | 9 | 9 |
| care | 0 | 0 | 0 | 5 | 5 |
| **Total** | 2388 | 299 | 299 | 14 | 3000 |

## Vocabulary and text integrity

| Reference | Matched | Coverage |
|---|---:|---:|
| Canonical OK words in train | 192 / 192 | 100.0% |
| Canonical OK words overall | 192 / 192 | 100.0% |
| Raw OK forms · literal | 190 / 263 | 72.24% |
| Raw OK forms · alias_aware | 262 / 263 | 99.62% |
| All Encoder forms · literal | 279 / 397 | 70.28% |
| All Encoder forms · alias_aware | 373 / 397 | 93.95% |
| Reviewed word list · literal | 308 / 364 | 84.62% |
| Reviewed word list · alias_aware | 340 / 364 | 93.41% |

The denominator uses Arabic word forms from all 12,000 Encoder examples. Core uses OK examples, explicit project spelling aliases and no detached ف or ل. The separate selection list includes phrases counted by contiguous whole words. BPE fragments and digits are outside these word metrics.

Training covers 36 Arabic characters and space. CTC blank has ID 0 and space has ID 1. The 38 classes come from the reviewed generated alphabet.

Exact duplicates 0. Normalized duplicates 0. The comparison rules linked 1910 pairs and found 0 groups crossing splits.

Longest estimated read 4.47 s. Review queue 727 rows. Timing, accent, occasional formal number variants and TTS hints require listening.

## Source review

The current STT draft and revised CSV contain 3,200 prompts each, including 303 routine and 123 care rows. The newly authored bank keeps nine and five literal phrases. It drops expanded triggers, chained actions, emergency dialogues, repeated wake calls and awkward combinations such as «درجة لمبة» and «مستوى شاشة».

The Encoder installation is a mock matrix. Home metadata checks the device, action, room and setting. Extra contexts and room-free requests are marked separately. No row grants permission to actuate a device.

## Evaluation

Validation holds out location-first questions such as «في الصالة ممكن تشغل المروحة». Test holds out object-first requests with a pronoun and دلوقتي. Related rows travel together. The repair subset tests whether meaning-changing words survive transcription.

The JSON report lists word counts, omissions, alias-aware matches, character and boundary pairs, templates, split groups and setting frequencies. The manual review CSV prioritizes rows for listening. The phrase «انا داخل نام» is preserved literally and should be confirmed before recording.

Speaker separation is pending. Check actual recording IDs, speakers, family origins and audio hashes before evaluation.
