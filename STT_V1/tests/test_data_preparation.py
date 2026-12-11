import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_preparation import normalize_transcript, prepare
from orthography import canonicalize


class DataPreparationTests(unittest.TestCase):
    def test_normalization_preserves_meaning(self):
        self.assertEqual(normalize_transcript('  شَغّل  النـور '), 'شغل النور')
        for text in ['متشغلش النور', 'اطفيه', 'شغل نور الصالة', 'ما تقفلش المروحة', 'على علي ة ه']:
            self.assertEqual(normalize_transcript(text), text)

    def test_reproducibility_and_unique_prompts(self):
        first = prepare(ROOT)
        self.assertEqual(first, prepare(ROOT))
        rows = first[0]
        self.assertEqual(len(rows), len({r['prompt_text'] for r in rows}))
        self.assertEqual(len(rows), len({r['prompt_id'] for r in rows}))
        self.assertTrue(all(r['review_status'] == 'pending' for r in rows))
        self.assertTrue(all('target' not in r and 'valid' not in r for r in rows))

    def test_linguistic_coverage(self):
        rows, _, report = prepare(ROOT)
        families = {r['family_id'] for r in rows}
        self.assertTrue({'LIGHT_direct', 'LIGHT_location', 'LIGHT_negation',
                         'BELL_direct', 'missing_room', 'question_light'} <= families)
        texts = {r['transcript'] for r in rows}
        self.assertTrue({'اطفيه', 'لا متشغلش النور', 'افتح الشباك'} <= texts)
        self.assertTrue({'اطفيه', 'لا متشغلش النور', 'افتح الشباك'} <= {normalize_transcript(r['prompt_text']) for r in rows})
        self.assertGreater(report['without_standalone_fi'], report['with_standalone_fi'])
        self.assertEqual(report['with_standalone_fi'] + report['without_standalone_fi'], len(rows))

    def test_alphabet_and_coverage_accounting(self):
        rows, alphabet, report = prepare(ROOT)
        tokens = alphabet['tokens']
        self.assertEqual(tokens[:2], ['<blank>', ' '])
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertTrue(all(set(r['transcript']) <= set(tokens[1:]) for r in rows))
        self.assertEqual(report['normalized_unique_entries'],
                         report['covered_entries_count'] + len(report['uncovered_entries']))
        self.assertEqual(report['audio_count'], 0)

    def test_tts_tashkeel_roundtrip_and_coverage(self):
        tashkeel = json.loads((ROOT / 'data/definitions/tts_tashkeel.json').read_text(encoding='utf-8'))['tokens']
        for plain, diacritized in tashkeel.items():
            self.assertEqual(normalize_transcript(diacritized), plain)
        rows, _, report = prepare(ROOT)
        for row in rows:
            self.assertEqual(row['prompt_text'], normalize_transcript(row['prompt_text']))
            self.assertEqual(canonicalize(row['actual_transcript']), row['transcript'])
            self.assertEqual(canonicalize(row['prompt_text']), row['transcript'])
            self.assertEqual(normalize_transcript(row['tts_text']), row['transcript'])
            for token in row['transcript'].split():
                self.assertIn(token, tashkeel)
        self.assertEqual(report['missing_tts_tashkeel_tokens'], [])
        by_transcript = {r['transcript']: r for r in rows}
        self.assertEqual(by_transcript['شغل نور الصالة']['tts_text'], 'شَغَّل نُور الصَّالَة')
        self.assertEqual(by_transcript['متشغلش نور الصالة']['tts_text'], 'مَتْشَغَّلْش نُور الصَّالَة')
        self.assertEqual(by_transcript['شغل النور في الصالة']['tts_text'], 'شَغَّل النُّور فِي الصَّالَة')

    def test_balanced_buckets_splits_phonetics_and_immutable_ids(self):
        rows, _, report = prepare(ROOT)
        self.assertEqual(len(rows), 1400)
        self.assertEqual(report['vad_non_speech_prompt_count'], 16)
        self.assertEqual(
            report['bucket_counts'],
            {
                'confirmations_short': 140,
                'general_egyptian': 280,
                'individual_words': 70,
                'negation_self_correction': 140,
                'numbers_timing_queries': 140,
                'routines_care_emergency': 140,
                'smart_home_commands': 490,
            },
        )
        self.assertEqual(report['uncovered_entries'], [])
        self.assertEqual(report['encoder_uncovered_tokens'], [])
        self.assertEqual(report['spelling_inconsistencies'], [])
        self.assertEqual(report['word_frequency_stats']['vocab_entries_under_2_occurrences'], [])
        self.assertEqual(report['phonetic_audit']['missing_arabic_letters'], [])
        self.assertEqual(report['split_audit']['train_val_group_overlap'], 0)
        self.assertEqual(report['split_audit']['train_test_group_overlap'], 0)
        self.assertEqual(report['split_audit']['val_test_group_overlap'], 0)
        self.assertEqual(report['split_audit']['tts_on_eval_leaks'], 0)

        forbidden_nlu_keys = {
            'target', 'action', 'device', 'room', 'intent',
            'status', 'reason', 'installed', 'expected_json', 'valid',
        }
        for row in rows:
            self.assertTrue(forbidden_nlu_keys.isdisjoint(row.keys()))

        registry = json.loads((ROOT / 'data/definitions/prompt_id_registry.json').read_text(encoding='utf-8'))
        matched_registry = 0
        for row in rows:
            expected_id = registry.get(row['transcript']) or registry.get(row['prompt_text'])
            if expected_id is not None:
                self.assertEqual(row['prompt_id'], expected_id)
                matched_registry += 1
        self.assertGreaterEqual(matched_registry, 100)
        self.assertEqual(
            next(r['prompt_id'] for r in rows if r['transcript'] == 'شغل النور في الصالة'),
            'p_7011f94cb66206fa',
        )


if __name__ == '__main__':
    unittest.main()
