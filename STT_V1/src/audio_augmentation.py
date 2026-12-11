"""Training-only audio and spectrogram augmentations (noise, reverb, speed, volume, SpecAugment)."""
from __future__ import annotations

import numpy as np

from audio_preprocessing import TARGET_SAMPLE_RATE, resample_linear


def _require_train_split(split: str) -> None:
    if split != "train":
        raise ValueError(f"Audio augmentation is restricted to train split, got split={split!r}")


def add_background_noise(
    samples: np.ndarray,
    noise_samples: np.ndarray | None = None,
    snr_db: float = 15.0,
    rng: np.random.Generator | None = None,
    split: str = "train",
) -> np.ndarray:
    """Mix background noise (or synthetic pink/white ambient noise) at a target SNR in dB."""
    _require_train_split(split)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr.copy()
    gen = rng or np.random.default_rng()
    if noise_samples is None or len(noise_samples) == 0:
        noise = gen.standard_normal(arr.size).astype(np.float32)
    else:
        src_noise = np.asarray(noise_samples, dtype=np.float32).reshape(-1)
        if src_noise.size < arr.size:
            repeats = int(np.ceil(arr.size / src_noise.size))
            src_noise = np.tile(src_noise, repeats)
        start = int(gen.integers(0, src_noise.size - arr.size + 1))
        noise = src_noise[start : start + arr.size]

    sig_rms = float(np.sqrt(np.mean(np.square(arr))))
    noise_rms = float(np.sqrt(np.mean(np.square(noise))))
    if sig_rms == 0.0 or noise_rms == 0.0:
        return arr.copy()
    scale = (sig_rms / (10.0 ** (snr_db / 20.0))) / noise_rms
    mixed = arr + scale * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def apply_room_reverb(
    samples: np.ndarray,
    rt60_sec: float = 0.28,
    wet_mix: float = 0.3,
    sample_rate: int = TARGET_SAMPLE_RATE,
    rng: np.random.Generator | None = None,
    split: str = "train",
) -> np.ndarray:
    """Convolve audio with a lightweight synthetic room impulse response (RIR)."""
    _require_train_split(split)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or rt60_sec <= 0:
        return arr.copy()
    gen = rng or np.random.default_rng()
    rir_len = max(64, int(round(rt60_sec * sample_rate)))
    t = np.arange(rir_len, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(rt60_sec, 1e-3)).astype(np.float32)
    rir = gen.standard_normal(rir_len).astype(np.float32) * decay
    rir[0] = 1.0
    rir = rir / max(float(np.linalg.norm(rir)), 1e-8)
    wet = np.convolve(arr, rir, mode="full")[: arr.size].astype(np.float32)
    out = (1.0 - wet_mix) * arr + wet_mix * wet
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def perturb_speed(
    samples: np.ndarray,
    speed_factor: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    split: str = "train",
) -> np.ndarray:
    """Apply speed perturbation (e.g. 0.9x..1.1x) by resampling timeline."""
    _require_train_split(split)
    if not 0.7 <= speed_factor <= 1.4:
        raise ValueError(f"speed_factor out of safe range [0.7, 1.4]: {speed_factor}")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or abs(speed_factor - 1.0) < 1e-6:
        return arr.copy()
    target_len = max(1, int(round(arr.size / speed_factor)))
    src_pos = np.linspace(0.0, arr.size - 1, num=target_len, dtype=np.float64)
    idx_pos = np.arange(arr.size, dtype=np.float64)
    return np.interp(src_pos, idx_pos, arr).astype(np.float32)


def vary_volume(
    samples: np.ndarray,
    gain_db: float = 0.0,
    split: str = "train",
) -> np.ndarray:
    """Scale signal amplitude by gain_db with soft peak protection."""
    _require_train_split(split)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr.copy()
    scaled = arr * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = scaled * (0.98 / peak)
    return scaled.astype(np.float32)


def spec_augment(
    features: np.ndarray,
    freq_mask_param: int = 6,
    time_mask_param: int = 12,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    rng: np.random.Generator | None = None,
    split: str = "train",
) -> np.ndarray:
    """Apply SpecAugment time and frequency masking to [frames, mel_bins] features."""
    _require_train_split(split)
    spec = np.asarray(features, dtype=np.float32).copy()
    if spec.ndim != 2:
        raise ValueError(f"Expected 2D [frames, mel_bins] array, got {spec.shape}")
    frames, bins = spec.shape
    gen = rng or np.random.default_rng()
    fill = float(np.mean(spec)) if spec.size else 0.0

    for _ in range(num_freq_masks):
        width = int(gen.integers(0, min(freq_mask_param, bins) + 1))
        if width > 0 and bins > width:
            f0 = int(gen.integers(0, bins - width + 1))
            spec[:, f0 : f0 + width] = fill
    for _ in range(num_time_masks):
        width = int(gen.integers(0, min(time_mask_param, frames) + 1))
        if width > 0 and frames > width:
            t0 = int(gen.integers(0, frames - width + 1))
            spec[t0 : t0 + width, :] = fill
    return spec


def augment_training_waveform(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    split: str = "train",
    rng: np.random.Generator | None = None,
    noise_samples: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Run randomized train-only waveform augmentation pipeline and return provenance metadata."""
    _require_train_split(split)
    gen = rng or np.random.default_rng()
    speed = float(gen.choice([0.9, 0.95, 1.0, 1.05, 1.1]))
    gain_db = float(gen.uniform(-6.0, 6.0))
    snr_db = float(gen.uniform(10.0, 25.0))
    rt60 = float(gen.uniform(0.15, 0.4))

    out = perturb_speed(samples, speed_factor=speed, sample_rate=sample_rate, split=split)
    if gen.random() < 0.7:
        out = apply_room_reverb(out, rt60_sec=rt60, wet_mix=0.25, sample_rate=sample_rate, rng=gen, split=split)
    if gen.random() < 0.8:
        out = add_background_noise(out, noise_samples=noise_samples, snr_db=snr_db, rng=gen, split=split)
    out = vary_volume(out, gain_db=gain_db, split=split)
    return out, {
        "speed_factor": round(speed, 3),
        "gain_db": round(gain_db, 2),
        "snr_db": round(snr_db, 2),
        "rt60_sec": round(rt60, 3),
    }
