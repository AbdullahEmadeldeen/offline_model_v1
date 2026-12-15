from pathlib import Path
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from nile_audition import select_prompts, check_reference


class NileAuditionTests(unittest.TestCase):
    def test_selection_covers_distinct_cases(self):
        rows = select_prompts(ROOT)
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r['prompt_id'] for r in rows}), 20)
        categories = {r['category'] for r in rows}
        self.assertTrue({'negation', 'set_numeric', 'status_question', 'self_correction', 'routine', 'care'} <= categories)

    def test_reference_validation(self):
        with self.assertRaises(ValueError):
            check_reference(None)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'reference.wav'
            for frame, valid in [(b'\x00\x00', False), (b'\xe8\x03', True)]:
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    wav.writeframes(frame * 16000 * 6)
                if valid:
                    self.assertEqual(check_reference(path), path.resolve())
                else:
                    with self.assertRaises(ValueError):
                        check_reference(path)


if __name__ == '__main__':
    unittest.main()
