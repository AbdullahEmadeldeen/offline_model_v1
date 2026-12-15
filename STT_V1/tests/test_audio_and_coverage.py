import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_preparation import inspect_wav, convert_to_wav, select_audition
from orthography import canonicalize


class ExpandedCoverageTests(unittest.TestCase):
    def test_spelling_and_lexical_distinctions(self):
        self.assertEqual(canonicalize("اطفى النور دلوقتى"), "اطفي النور دلوقتي")
        self.assertEqual(canonicalize("ارفعلى النور"), "ارفعلي النور")
        for text in ["على علي", "اثنين اتنين", "ثلاثة تلاتة", "التلاجة الثلاجة", "ة ه", "ما تقفلش النور"]:
            self.assertEqual(canonicalize(text), text)
        self.assertEqual(canonicalize("ماتشغلش النور"), "متشغلش النور")
        self.assertEqual(canonicalize("انا داخل اذاكر"), "أنا داخل أذاكر")
        self.assertEqual(canonicalize("انا داخل اشتغل"), "أنا داخل أشتغل")

    def test_complete_lexical_coverage_and_audition_selection(self):
        rows = [
            json.loads(line)
            for line in (ROOT / "data/generated/prompts_draft.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        texts = {r["transcript"] for r in rows}
        for t in [
            "شغل جرس الصالة",
            "شغل مروحة أوضة واحد",
            "شغل تلفزيون أوضة رقم واحد",
            "خلي حرارة تكييف الصالة على سبعتاشر",
            "خلي صوت تلفزيون الصالة على تسعة",
            "افتحه",
            "اقفلها",
            "شغللي نور الصالة",
            "صباح الخير",
            "أنا داخل أنام",
            "تمام أخدت الدوا",
        ]:
            self.assertIn(t, texts)
        self.assertEqual(len(select_audition(rows)), 6)


class AudioInspectionTests(unittest.TestCase):
    def make_wav(self, path, rate=16000, samples=(0, 1000, -1000, 0)):
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            f.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    def test_wav_format_silence_and_clipping(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "fixture.wav"
            self.make_wav(p)
            self.assertEqual(inspect_wav(p)["warnings"], [])
            self.make_wav(p, samples=(0, 0))
            self.assertIn("silent", inspect_wav(p)["warnings"])
            self.make_wav(p, samples=(32767, -32768))
            self.assertIn("possible_clipping", inspect_wav(p)["warnings"])
            self.make_wav(p, rate=8000)
            with self.assertRaises(ValueError):
                inspect_wav(p)

    def test_original_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "original.wav"
            self.make_wav(p)
            before = p.read_bytes()
            with self.assertRaises(FileExistsError):
                convert_to_wav(p, p)
            self.assertEqual(before, p.read_bytes())


if __name__ == "__main__":
    unittest.main()
