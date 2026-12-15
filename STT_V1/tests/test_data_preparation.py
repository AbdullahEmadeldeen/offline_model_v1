import csv
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_prompts_v2 import EXCLUDED_ENCODER_TOKENS, TARGET_QUOTAS
from data_preparation import _load_encoder_reference_tokens, normalize_transcript
from orthography import canonicalize, detect_spelling_inconsistencies
from split_and_leakage import validate_prompt_split_isolation


class DataPreparationTests(unittest.TestCase):
    def _load_corpus(self) -> list[dict]:
        rows = [
            json.loads(line)
            for line in (ROOT / "data/generated/prompts_draft.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        return rows

    def test_normalization_preserves_meaning(self):
        self.assertEqual(normalize_transcript("  شَغّل  النـور "), "شغل النور")
        for text in ["متشغلش النور", "اطفيه", "شغل نور الصالة", "ما تقفلش المروحة", "على علي ة ه"]:
            self.assertEqual(normalize_transcript(text), text)

    def test_unique_prompts_and_no_nlu_leakage(self):
        rows = self._load_corpus()
        self.assertEqual(len(rows), 3200)
        self.assertEqual(len(rows), len({r["prompt_text"] for r in rows}))
        self.assertEqual(len(rows), len({r["transcript"] for r in rows}))
        self.assertEqual(len(rows), len({r["prompt_id"] for r in rows}))
        self.assertTrue(all(r["review_status"] == "pending" for r in rows))
        forbidden_nlu_keys = {
            "target", "action", "device", "room", "intent",
            "status", "reason", "installed", "expected_json", "valid",
        }
        for row in rows:
            self.assertTrue(forbidden_nlu_keys.isdisjoint(row.keys()))

    def test_routines_care_and_encoder_coverage(self):
        rows = self._load_corpus()
        texts = {r["transcript"] for r in rows}
        train_texts = {r["transcript"] for r in rows if r["proposed_split"] == "train"}

        required_routines = [
            "صباح الخير", "مساء الخير", "أنا نازل", "أنا خارج", "أنا رجعت",
            "أنا صحيت", "أنا داخل أنام", "أنا داخل أذاكر", "أنا داخل أشتغل",
        ]
        required_care = ["تمام", "أنا تمام", "كويس", "أخدت الدوا", "تمام أخدت الدوا"]
        for phrase in required_routines + required_care:
            self.assertIn(phrase, train_texts)

        # Single-command smart home anchors
        for anchor in ["شغل نور الصالة", "شغل النور في الصالة", "افتحه", "اقفلها", "افتح الشباك"]:
            self.assertIn(anchor, texts)

        # Target encoder tokens 100% covered & every unique corpus token >= 10 occurrences
        ref = _load_encoder_reference_tokens(ROOT, {
            "encoder_reference_paths": {
                "lexicon": "../data/definitions/lexicon.yaml",
                "templates": "../data/definitions/templates.yaml",
                "negative_templates": "../data/definitions/negative_templates.yaml",
                "generated_splits": [
                    "../data/generated/train.jsonl",
                    "../data/generated/val.jsonl",
                    "../data/generated/test.jsonl",
                ],
                "challenge_dir": "../data/challenge",
            }
        })
        target_enc = [w for w in ref["non_digits"] if w not in EXCLUDED_ENCODER_TOKENS]
        wc = Counter()
        for r in rows:
            wc.update(r["transcript"].split())

        self.assertEqual([w for w in target_enc if wc[w] == 0], [])
        self.assertEqual({w: c for w, c in wc.items() if c < 10}, {})

    def test_alphabet_tashkeel_and_spelling(self):
        rows = self._load_corpus()
        alphabet = json.loads((ROOT / "data/generated/alphabet_draft.json").read_text(encoding="utf-8"))
        tokens = alphabet["tokens"]
        self.assertEqual(tokens[:2], ["<blank>", " "])
        self.assertEqual(len(tokens), len(set(tokens)))

        tashkeel = json.loads((ROOT / "data/definitions/tts_tashkeel.json").read_text(encoding="utf-8"))["tokens"]
        for row in rows:
            self.assertTrue(set(row["transcript"]) <= set(tokens[1:]))
            self.assertEqual(row["prompt_text"], normalize_transcript(row["prompt_text"]))
            self.assertEqual(canonicalize(row["actual_transcript"]), row["transcript"])
            self.assertEqual(canonicalize(row["prompt_text"]), row["transcript"])
            self.assertEqual(normalize_transcript(row["tts_text"]), row["transcript"])
            for tok in row["transcript"].split():
                self.assertIn(tok, tashkeel)

        self.assertEqual(detect_spelling_inconsistencies([r["transcript"] for r in rows]), [])

    def test_balanced_buckets_splits_and_audio_ready_files(self):
        rows = self._load_corpus()
        self.assertEqual(dict(Counter(r["collection_bucket"] for r in rows)), TARGET_QUOTAS)
        audit = validate_prompt_split_isolation(rows)
        self.assertEqual(audit["split_counts"], {"train": 2560, "val": 320, "test": 320})
        self.assertEqual(audit["train_val_group_overlap"], 0)
        self.assertEqual(audit["train_test_group_overlap"], 0)
        self.assertEqual(audit["val_test_group_overlap"], 0)
        self.assertEqual(audit["tts_on_eval_leaks"], 0)

        namma_rows = [
            json.loads(line)
            for line in (ROOT / "NAMMA_colab/data/prompts_full.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(namma_rows), 2560)
        self.assertTrue(all(r["proposed_split"] == "train" and r["tts_allowed"] is True for r in namma_rows))

        with (ROOT / "recorder/prompts.csv").open("r", encoding="utf-8-sig", newline="") as f:
            rec_rows = list(csv.DictReader(f))
        self.assertEqual(len(rec_rows), 3200)


if __name__ == "__main__":
    unittest.main()
