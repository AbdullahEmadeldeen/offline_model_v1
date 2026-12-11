"""Generate review-only Egyptian speech on Google Colab with multi-voice auto-switching."""
from pathlib import Path
import argparse
import asyncio
import concurrent.futures
import copy
import gc
import hashlib
import json
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
MAX_PROMPTS = None  # None means every prompt; use an integer to limit generation.
START_INDEX = 0
DEVICE = "cuda"
CPU_FALLBACK = True
REFERENCE_AUDIO = None  # Optional path to force a single Egyptian reference WAV.
MULTI_VOICE = True  # Auto-switch across multiple voices when REFERENCE_AUDIO is None.
INCLUDE_DEFAULT_VOICE = True  # Include the bundled NAMAA default male voice in rotation.
AUTO_BOOTSTRAP_VOICES = True  # Auto-create Egyptian female/male reference clips in VOICES_DIR if missing.
VOICE_SWITCH_MODE = "round_robin"  # "round_robin" or "seeded"
SEED = 42
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
VOICES_DIR = ROOT / "voices"
PROMPTS_FILE = ROOT / "data" / "prompts_full.jsonl"
MODEL_ID = "NAMAA-Space/NAMAA-Egyptian-TTS"
BASE_ID = "ResembleAI/chatterbox"
BASE_FILES = ["ve.pt", "s3gen.pt", "conds.pt",
              "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json"]
T3_FILE = "t3_mtl23ls_v2.safetensors"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
BOOTSTRAP_TEXT = (
    "أَهْلًا بِيكُم، النَّهَارْدَة الجَوّ جَمِيل جِدًّا وَالشَّمْس طَالْعَة، "
    "وَكُلّ حَاجَة فِي البِيت شَغَّالَة تَمَام وَالدُّنْيَا هَادْيَة."
)
PRESET_VOICES = [
    ("egyptian_female_salma", "ar-EG-SalmaNeural", "+0Hz", "+0%"),
    ("egyptian_female_warm", "ar-EG-SalmaNeural", "-8Hz", "-4%"),
    ("egyptian_male_shakir", "ar-EG-ShakirNeural", "+0Hz", "+0%"),
    ("egyptian_male_deep", "ar-EG-ShakirNeural", "-10Hz", "-4%"),
]


def _run_async(coro):
    """Run an async coroutine safely from either a standard script or an active Jupyter/Colab loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _convert_mp3_to_wav(mp3_path, wav_path):
    """Convert an MP3 bootstrap voice clip to mono 24 kHz PCM16 WAV."""
    tmp_wav = wav_path.with_suffix(".tmp.wav")
    ffmpeg_cmd = shutil.which("ffmpeg")
    if ffmpeg_cmd:
        subprocess.run(
            [ffmpeg_cmd, "-y", "-v", "error", "-i", str(mp3_path),
             "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(tmp_wav)],
            check=True,
        )
        tmp_wav.replace(wav_path)
        return
    import torchaudio
    import soundfile as sf
    waveform, sample_rate = torchaudio.load(str(mp3_path))
    if sample_rate != 24000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 24000)
    mono = waveform.mean(dim=0).detach().cpu().numpy()
    sf.write(tmp_wav, mono, 24000, subtype="PCM_16")
    tmp_wav.replace(wav_path)


def bootstrap_voices(voices_dir=None):
    """Ensure preset Egyptian female and male reference WAVs exist in VOICES_DIR."""
    import edge_tts
    target_dir = Path(voices_dir or VOICES_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for name, edge_voice, pitch, rate in PRESET_VOICES:
        wav_path = target_dir / f"{name}.wav"
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            continue
        with tempfile.TemporaryDirectory(prefix="voice-bootstrap-") as tmpdir:
            tmp_mp3 = Path(tmpdir) / f"{name}.mp3"

            async def _save():
                comm = edge_tts.Communicate(BOOTSTRAP_TEXT, voice=edge_voice, pitch=pitch, rate=rate)
                await comm.save(str(tmp_mp3))

            _run_async(_save())
            _convert_mp3_to_wav(tmp_mp3, wav_path)
        created.append(wav_path.name)
    if created:
        print("Bootstrapped reference voices:", ", ".join(created))
    return target_dir


def prepare_voices():
    """Return ordered list of (voice_name, path_or_None) entries for synthesis."""
    if REFERENCE_AUDIO:
        ref = Path(REFERENCE_AUDIO)
        if not ref.is_file():
            raise FileNotFoundError(ref)
        return [(ref.stem, ref)]
    if not MULTI_VOICE:
        return [("default_male", None)]

    voices_dir = Path(VOICES_DIR)
    if AUTO_BOOTSTRAP_VOICES:
        try:
            bootstrap_voices(voices_dir)
        except Exception as exc:
            print(f"Warning: could not bootstrap preset voices ({type(exc).__name__}: {exc}).")

    discovered = {}
    if voices_dir.is_dir():
        for path in sorted(voices_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS and not path.name.endswith(".tmp.wav"):
                discovered[path.stem] = path

    ordered = []
    # Put a female voice first, then default_male, then remaining preset/custom voices.
    preset_names = [name for name, *_ in PRESET_VOICES]
    if preset_names and preset_names[0] in discovered:
        ordered.append((preset_names[0], discovered.pop(preset_names[0])))
    if INCLUDE_DEFAULT_VOICE:
        ordered.append(("default_male", None))
    for name in preset_names[1:]:
        if name in discovered:
            ordered.append((name, discovered.pop(name)))
    for name in sorted(discovered):
        ordered.append((name, discovered[name]))

    if not ordered:
        ordered.append(("default_male", None))
    return ordered


def _select_voice(voices, index, prompt_id):
    """Choose a voice entry according to VOICE_SWITCH_MODE."""
    if len(voices) == 1:
        return voices[0]
    if VOICE_SWITCH_MODE == "round_robin":
        return voices[(START_INDEX + index) % len(voices)]
    if VOICE_SWITCH_MODE == "seeded":
        digest = hashlib.sha256(f"{SEED}:{prompt_id}".encode("utf-8")).digest()
        return voices[int.from_bytes(digest[:8], "big") % len(voices)]
    raise ValueError(f"Unsupported VOICE_SWITCH_MODE: {VOICE_SWITCH_MODE!r}")


def read_prompts():
    """Load and validate the prompt snapshot slice configured by START_INDEX and MAX_PROMPTS."""
    prompts_file = Path(PROMPTS_FILE)
    rows = [json.loads(line) for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if START_INDEX < 0 or (MAX_PROMPTS is not None and MAX_PROMPTS < 0):
        raise ValueError("Prompt limits must be nonnegative.")
    for row in rows:
        if not row.get("prompt_text") or not row.get("transcript"):
            raise ValueError("Missing prompt or transcript.")
    return rows[START_INDEX:None if MAX_PROMPTS is None else START_INDEX + MAX_PROMPTS]


def download_models():
    """Download Egyptian T3 weights and required Chatterbox base assets into MODEL_DIR."""
    from huggingface_hub import hf_hub_download
    model_dir = Path(MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in BASE_FILES:
        hf_hub_download(BASE_ID, filename, local_dir=model_dir)
    hf_hub_download(MODEL_ID, T3_FILE, local_dir=model_dir)


def load_model(device):
    """Load ChatterboxMultilingualTTS from MODEL_DIR onto CPU first, then move to target device."""
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    model_dir = Path(MODEL_DIR)
    missing = [name for name in BASE_FILES + [T3_FILE] if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Run download_models() or `python run.py --download` first. Missing: " + ", ".join(missing))
    # Load on CPU first to avoid transient GPU allocation during checkpoint loading.
    model = ChatterboxMultilingualTTS.from_local(model_dir, device="cpu")
    if device != "cpu":
        for part in (model.t3, model.s3gen, model.ve):
            part.to(device)
        if model.conds is not None:
            model.conds.to(device)
        model.device = device
    return model


def _build_voice_conditionals(model, voices):
    """Pre-compute and cache Conditionals per voice so switching between prompts is zero-overhead."""
    default_conds = copy.deepcopy(model.conds)
    cache = {}
    for voice_name, voice_path in voices:
        if voice_path is None:
            cache[voice_name] = default_conds
        else:
            model.prepare_conditionals(str(voice_path))
            cache[voice_name] = copy.deepcopy(model.conds)
    return cache


def generate_audio(rows):
    """Synthesize mono 16 kHz PCM16 WAVs and JSON metadata while auto-switching across voices."""
    import torch
    import torchaudio
    import soundfile as sf

    output_dir = Path(OUTPUT_DIR)
    device = DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu"
    voices = prepare_voices()
    voice_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        for name, path in voices
    }
    print(f"Active voices ({len(voices)}, mode={VOICE_SWITCH_MODE}): {', '.join(name for name, _ in voices)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model = None
    voice_conds = None
    try:
        model = load_model(device)
        voice_conds = _build_voice_conditionals(model, voices)
    except torch.cuda.OutOfMemoryError:
        if not CPU_FALLBACK:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        device = "cpu"
        model = load_model(device)
        voice_conds = _build_voice_conditionals(model, voices)

    generated = 0
    skipped = 0
    total = len(rows)

    for index, row in enumerate(rows):
        voice_name, _ = _select_voice(voices, index, row["prompt_id"])
        settings = {
            "model": MODEL_ID,
            "seed": SEED,
            "voice": voice_name,
            "reference": voice_hashes[voice_name],
        }
        key = hashlib.sha256(json.dumps([row, settings], sort_keys=True).encode()).hexdigest()[:20]
        wav_path = output_dir / (key + ".wav")
        meta_path = output_dir / (key + ".json")
        if wav_path.exists() and meta_path.exists():
            skipped += 1
            continue

        while True:
            try:
                model.conds = voice_conds[voice_name]
                torch.manual_seed(SEED)
                with torch.inference_mode():
                    tts_input = row.get("tts_text") or row["prompt_text"]
                    wav = model.generate(tts_input, language_id="ar", audio_prompt_path=None)
                break
            except torch.cuda.OutOfMemoryError:
                if device != "cuda" or not CPU_FALLBACK:
                    raise
                print("GPU memory exhausted; continuing on CPU.")
                model = None
                voice_conds = None
                gc.collect()
                torch.cuda.empty_cache()
                device = "cpu"
                model = load_model(device)
                voice_conds = _build_voice_conditionals(model, voices)

        wav = wav.detach().cpu().float()
        wav = torchaudio.functional.resample(wav, model.sr, 16000).mean(dim=0)
        if not torch.isfinite(wav).all() or wav.numel() == 0:
            raise ValueError("Invalid generated audio.")

        tmp_wav = wav_path.with_suffix(".tmp.wav")
        sf.write(tmp_wav, wav.numpy(), 16000, subtype="PCM_16")
        tmp_wav.replace(wav_path)

        metadata = {
            **row,
            **settings,
            "audio_path": wav_path.name,
            "review_status": "pending",
            "usage": "train_candidate",
            "source_type": "synthetic",
            "device": device,
            "sample_rate": 16000,
            "duration_seconds": wav.numel() / 16000,
        }
        tmp_meta = meta_path.with_suffix(".tmp.json")
        tmp_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(meta_path)

        generated += 1
        print(f"{index + 1}/{total} [{voice_name}]: {wav_path.name} ({metadata['duration_seconds']:.2f}s)", flush=True)

    print(f"Done. Generated: {generated}, Skipped existing: {skipped}, Total selected: {total}")


def main():
    global MAX_PROMPTS, START_INDEX, DEVICE, REFERENCE_AUDIO, MODEL_DIR, OUTPUT_DIR
    global VOICES_DIR, MULTI_VOICE, AUTO_BOOTSTRAP_VOICES, VOICE_SWITCH_MODE
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--bootstrap-voices", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--reference-audio", type=str, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--voices-dir", type=Path, default=None)
    parser.add_argument("--single-voice", action="store_true")
    parser.add_argument("--no-bootstrap-voices", action="store_true")
    parser.add_argument("--voice-mode", choices=("round_robin", "seeded"), default=None)
    args = parser.parse_args()

    if args.max_prompts is not None:
        MAX_PROMPTS = args.max_prompts
    if args.start_index is not None:
        START_INDEX = args.start_index
    if args.device is not None:
        DEVICE = args.device
    if args.reference_audio is not None:
        REFERENCE_AUDIO = args.reference_audio
    if args.model_dir is not None:
        MODEL_DIR = args.model_dir
    if args.output_dir is not None:
        OUTPUT_DIR = args.output_dir
    if args.voices_dir is not None:
        VOICES_DIR = args.voices_dir
    if args.single_voice:
        MULTI_VOICE = False
    if args.no_bootstrap_voices:
        AUTO_BOOTSTRAP_VOICES = False
    if args.voice_mode is not None:
        VOICE_SWITCH_MODE = args.voice_mode

    rows = read_prompts()
    print(f"Selected {len(rows)} prompts. MAX_PROMPTS={MAX_PROMPTS}, START_INDEX={START_INDEX}")
    if args.preview:
        return
    if args.bootstrap_voices:
        bootstrap_voices()
        return
    if args.download:
        download_models()
        return
    generate_audio(rows)


if __name__ == "__main__":
    main()
