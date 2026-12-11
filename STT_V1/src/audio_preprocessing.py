"""Raw-preserving audio preprocessing to 16 kHz mono 16-bit signed PCM WAV."""
from __future__ import annotations

import io
from pathlib import Path
import struct
import wave

import numpy as np

from audio_preparation import convert_to_wav, inspect_wav

TARGET_SAMPLE_RATE = 16000


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample a 1D float32 audio signal cleanly to dst_rate."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or arr.size == 0:
        return arr.copy()
    dst_len = max(1, int(round(arr.size * dst_rate / src_rate)))
    src_pos = np.linspace(0.0, arr.size - 1, num=dst_len, dtype=np.float64)
    idx_pos = np.arange(arr.size, dtype=np.float64)
    return np.interp(src_pos, idx_pos, arr).astype(np.float32)


def decode_wav_array(path_or_bytes: Path | bytes) -> tuple[np.ndarray, int]:
    """Read uncompressed PCM WAV (8/16/32-bit, mono/multi-channel) as [-1, 1] mono float32."""
    raw = Path(path_or_bytes).read_bytes() if isinstance(path_or_bytes, (str, Path)) else path_or_bytes
    with wave.open(io.BytesIO(raw), "rb") as wf:
        if wf.getcomptype() != "NONE":
            raise ValueError(f"Unsupported WAV compression: {wf.getcomptype()}")
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if channels <= 0 or rate <= 0:
        raise ValueError("Invalid WAV header")
    if sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32, copy=False), rate


def write_pcm16_wav(samples: np.ndarray, destination: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> dict:
    """Write float32 [-1, 1] mono audio to 16-bit PCM WAV without modifying any source files."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 32767.0 / 32768.0)
    pcm = np.round(arr * 32767.0).astype("<i2")
    with wave.open(str(destination), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return inspect_wav(destination)


def preprocess_raw_audio(source: Path, working_destination: Path, remove_dc: bool = True) -> dict:
    """Convert raw audio to working 16 kHz mono PCM16 WAV while leaving source untouched.

    Uses pure-NumPy PCM decoding for WAV inputs and falls back to ffmpeg via
    audio_preparation.convert_to_wav for non-WAV formats (mp3/m4a/ogg/flac).
    """
    source = Path(source).resolve()
    working_destination = Path(working_destination).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == working_destination or working_destination.exists():
        raise FileExistsError("Raw original must be preserved and destination must be new")
    if source.suffix.lower() == ".wav":
        samples, rate = decode_wav_array(source)
        if remove_dc and samples.size > 0:
            samples = samples - float(np.mean(samples))
        resampled = resample_linear(samples, rate, TARGET_SAMPLE_RATE)
        return write_pcm16_wav(resampled, working_destination, TARGET_SAMPLE_RATE)
    return convert_to_wav(source, working_destination)
