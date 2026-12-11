import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audio_augmentation import (  # noqa: E402
    add_background_noise,
    apply_room_reverb,
    augment_training_waveform,
    perturb_speed,
    spec_augment,
    vary_volume,
)
from audio_preprocessing import decode_wav_array, preprocess_raw_audio  # noqa: E402
from evaluation_metrics import evaluate_stt_predictions, levenshtein  # noqa: E402
from split_and_leakage import (  # noqa: E402
    assign_prompt_splits,
    validate_audio_manifest_splits,
    validate_prompt_split_isolation,
)


def _write_wav(path: Path, stereo_samples: list[tuple[float, float]], sample_rate: int = 48000) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for left, right in stereo_samples:
        l_int = max(-32768, min(32767, int(round(left * 32767.0))))
        r_int = max(-32768, min(32767, int(round(right * 32767.0))))
        frames.extend(struct.pack("<hh", l_int, r_int))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path.read_bytes()


class SplitAndLeakageTests(unittest.TestCase):
    def test_prompt_split_isolation_and_eval_tts_ban(self) -> None:
        rows = []
        for idx in range(20):
            rows.append(
                {
                    "prompt_id": f"p_{idx}",
                    "collection_bucket": "smart_home_commands",
                    "split_group": f"grp_{idx // 2}",
                    "pin_to_train": False,
                }
            )
        assign_prompt_splits(rows, {"train": 0.8, "val": 0.1, "test": 0.1}, unseen_eval_fraction=0.5, seed=42)
        audit = validate_prompt_split_isolation(rows)
        self.assertEqual(sum(audit["split_counts"].values()), 20)
        self.assertEqual(audit["train_val_group_overlap"], 0)
        self.assertEqual(audit["train_test_group_overlap"], 0)
        self.assertEqual(audit["val_test_group_overlap"], 0)
        self.assertEqual(audit["tts_on_eval_leaks"], 0)
        self.assertTrue(all(not r["tts_allowed"] for r in rows if r["proposed_split"] in ("val", "test")))
        self.assertTrue(all(r["tts_allowed"] for r in rows if r["proposed_split"] == "train"))

    def test_audio_manifest_validation_enforces_real_only_and_disjointness(self) -> None:
        valid_manifest = [
            {"recording_id": "r1", "split": "train", "source": "real", "speaker_id": "spk_1", "prompt_id": "p1"},
            {"recording_id": "r2", "split": "train", "source": "tts", "speaker_id": "tts_ar", "prompt_id": "p2", "parent_recording_id": ""},
            {"recording_id": "r3", "split": "train", "source": "real", "speaker_id": "spk_1", "prompt_id": "p1", "parent_recording_id": "r1"},
            {"recording_id": "r4", "split": "val", "source": "real", "speaker_id": "spk_2", "prompt_id": "p_val"},
            {"recording_id": "r5", "split": "test", "source": "real", "speaker_id": "spk_3", "prompt_id": "p_test"},
            {"recording_id": "r6", "split": "unassigned", "source": "real", "speaker_id": "", "prompt_id": "p_val"},
        ]
        summary = validate_audio_manifest_splits(valid_manifest, unseen_prompt_ids={"p_val", "p_test"})
        self.assertEqual(summary["assigned_counts"], {"train": 3, "val": 1, "test": 1})
        self.assertEqual(summary["errors"], [])

        bad_cases = [
            # TTS in val
            [
                {"recording_id": "bad1", "split": "val", "source": "tts", "speaker_id": "spk_2", "prompt_id": "p1"},
            ],
            # Speaker shared between train and test
            [
                {"recording_id": "bad2a", "split": "train", "source": "real", "speaker_id": "spk_shared", "prompt_id": "p1"},
                {"recording_id": "bad2b", "split": "test", "source": "real", "speaker_id": "spk_shared", "prompt_id": "p2"},
            ],
            # Augmented child in train derived from parent in val
            [
                {"recording_id": "parent_val", "split": "val", "source": "real", "speaker_id": "spk_v", "prompt_id": "p_v"},
                {"recording_id": "aug_train", "split": "train", "source": "real", "speaker_id": "spk_t", "prompt_id": "p_v2", "parent_recording_id": "parent_val"},
            ],
            # Unseen eval prompt leaked into train
            [
                {"recording_id": "bad4", "split": "train", "source": "tts", "speaker_id": "tts_ar", "prompt_id": "p_test"},
            ],
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError):
                validate_audio_manifest_splits(case, unseen_prompt_ids={"p_val", "p_test"})


class AudioPreprocessingTests(unittest.TestCase):
    def test_raw_preserved_and_converted_to_16k_mono_pcm16(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "raw" / "clip_48k_stereo.wav"
            working_path = tmp / "working" / "clip_16k_mono.wav"
            # 0.25s at 48kHz stereo with +0.1 DC offset
            samples = [(0.1 + 0.3 * np.sin(2.0 * np.pi * 440.0 * i / 48000.0), 0.1) for i in range(12000)]
            before_bytes = _write_wav(raw_path, samples, sample_rate=48000)

            info = preprocess_raw_audio(raw_path, working_path, remove_dc=True)
            self.assertEqual(raw_path.read_bytes(), before_bytes)
            self.assertEqual(info["channels"], 1)
            self.assertEqual(info["sample_rate_hz"], 16000)
            self.assertEqual(info["pcm_bits"], 16)
            self.assertAlmostEqual(info["duration_seconds"], 0.25, places=2)

            mono, rate = decode_wav_array(working_path)
            self.assertEqual(rate, 16000)
            self.assertLess(abs(float(np.mean(mono))), 0.01)

            with self.assertRaises(FileExistsError):
                preprocess_raw_audio(raw_path, working_path)
            with self.assertRaises(FileExistsError):
                preprocess_raw_audio(raw_path, raw_path)


class AudioAugmentationTests(unittest.TestCase):
    def test_train_only_augmentations_and_eval_guardrails(self) -> None:
        rng = np.random.default_rng(123)
        t = np.linspace(0.0, 0.5, num=8000, endpoint=False, dtype=np.float32)
        wave_arr = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

        noisy = add_background_noise(wave_arr, snr_db=12.0, rng=rng, split="train")
        self.assertEqual(noisy.shape, wave_arr.shape)
        self.assertLessEqual(float(np.max(np.abs(noisy))), 0.99)

        reverb = apply_room_reverb(wave_arr, rt60_sec=0.25, wet_mix=0.3, rng=rng, split="train")
        self.assertEqual(reverb.shape, wave_arr.shape)

        faster = perturb_speed(wave_arr, speed_factor=1.1, split="train")
        self.assertLess(len(faster), len(wave_arr))

        scaled = vary_volume(wave_arr, gain_db=-3.0, split="train")
        self.assertLess(float(np.max(np.abs(scaled))), float(np.max(np.abs(wave_arr))))

        spec = np.ones((40, 24), dtype=np.float32)
        masked = spec_augment(spec, rng=rng, split="train")
        self.assertEqual(masked.shape, spec.shape)

        aug_out, meta = augment_training_waveform(wave_arr, rng=rng, split="train")
        self.assertGreater(len(aug_out), 0)
        self.assertTrue({"speed_factor", "gain_db", "snr_db", "rt60_sec"} <= set(meta))

        for bad_split in ("val", "test"):
            with self.assertRaises(ValueError):
                add_background_noise(wave_arr, split=bad_split)
            with self.assertRaises(ValueError):
                apply_room_reverb(wave_arr, split=bad_split)
            with self.assertRaises(ValueError):
                perturb_speed(wave_arr, speed_factor=1.05, split=bad_split)
            with self.assertRaises(ValueError):
                vary_volume(wave_arr, gain_db=2.0, split=bad_split)
            with self.assertRaises(ValueError):
                spec_augment(spec, split=bad_split)
            with self.assertRaises(ValueError):
                augment_training_waveform(wave_arr, split=bad_split)


class EvaluationMetricsTests(unittest.TestCase):
    def test_stt_metrics_and_no_nlu_leakage(self) -> None:
        self.assertEqual(levenshtein("شغل", "شغ"), 1)
        records = [
            # Exact match with negation + critical verb + number
            {"reference": "شغل نور الصالة", "prediction": "شغل نور الصالة"},
            # Polarity flip error: متشغلش -> شغل
            {"reference": "متشغلش المروحة", "prediction": "شغل المروحة"},
            # Number error: اتنين وعشرين -> عشرين
            {"reference": "خلي التكييف على اتنين وعشرين", "prediction": "خلي التكييف على عشرين"},
            # VAD silence clean + VAD silence hallucination
            {"reference": "", "prediction": "", "is_non_speech": True},
            {"reference": "", "prediction": "نعم", "is_non_speech": True},
        ]
        metrics = evaluate_stt_predictions(records)
        self.assertEqual(metrics["speech_count"], 3)
        self.assertEqual(metrics["non_speech_count"], 2)
        self.assertAlmostEqual(metrics["sentence_accuracy"], 1.0 / 3.0, places=6)
        self.assertEqual(metrics["negation_evaluated_count"], 1)
        self.assertAlmostEqual(metrics["negation_error_rate"], 1.0, places=6)
        self.assertEqual(metrics["number_evaluated_count"], 1)
        self.assertAlmostEqual(metrics["number_accuracy"], 0.0, places=6)
        self.assertGreater(metrics["cer"], 0.0)
        self.assertGreater(metrics["wer"], 0.0)
        self.assertAlmostEqual(metrics["vad_hallucination_rate"], 0.5, places=6)
        self.assertTrue(
            {"intent_accuracy", "false_accept_rate", "slot_accuracy"}.isdisjoint(metrics.keys())
        )


class AuxiliarySeparationTests(unittest.TestCase):
    def test_encoder_noisy_variants_isolated_from_stt_prompts(self) -> None:
        aux_path = ROOT / "data/auxiliary/encoder_noisy_variants.jsonl"
        self.assertTrue(aux_path.is_file())
        aux_rows = [json.loads(line) for line in aux_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreater(len(aux_rows), 100)
        self.assertTrue(all(r["for_encoder_robustness_only"] and r["excluded_from_stt_training"] for r in aux_rows))

        stt_rows = [
            json.loads(line)
            for line in (ROOT / "data/generated/prompts_draft.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(all("noisy_variants" not in r for r in stt_rows))


if __name__ == "__main__":
    unittest.main()
