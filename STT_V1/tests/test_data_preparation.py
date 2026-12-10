import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_preparation import normalize_transcript, prepare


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
        texts = {r['prompt_text'] for r in rows}
        self.assertTrue({'اطفيه', 'لا متشغلش النور', 'افتح الشباك'} <= texts)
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


if __name__ == '__main__':
    unittest.main()
