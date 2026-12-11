"""Generate review-only Egyptian speech from the complete STT prompt snapshot."""
from pathlib import Path
import argparse
import gc
import hashlib
import json

ROOT = Path(__file__).resolve().parent
MAX_PROMPTS = None  # None means every prompt; use an integer to limit generation.
START_INDEX = 0
DEVICE = "cuda"
CPU_FALLBACK = True
REFERENCE_AUDIO = None  # Optional path to a clean Egyptian reference WAV.
SEED = 42
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
PROMPTS_FILE = ROOT / "data" / "prompts_full.jsonl"
MODEL_ID = "NAMAA-Space/NAMAA-Egyptian-TTS"
BASE_ID = "ResembleAI/chatterbox"
BASE_FILES = ["ve.pt", "s3gen.pt", "conds.pt",
              "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json"]
T3_FILE = "t3_mtl23ls_v2.safetensors"


def read_prompts():
    rows = [json.loads(line) for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if START_INDEX < 0 or (MAX_PROMPTS is not None and MAX_PROMPTS < 0):
        raise ValueError("Prompt limits must be nonnegative.")
    for row in rows:
        if not row.get("prompt_text") or not row.get("transcript"):
            raise ValueError("Missing prompt or transcript.")
    return rows[START_INDEX:None if MAX_PROMPTS is None else START_INDEX + MAX_PROMPTS]


def download_models():
    from huggingface_hub import hf_hub_download
    MODEL_DIR.mkdir(exist_ok=True)
    for filename in BASE_FILES:
        hf_hub_download(BASE_ID, filename, local_dir=MODEL_DIR)
    hf_hub_download(MODEL_ID, T3_FILE, local_dir=MODEL_DIR)


def load_model(device):
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    missing = [name for name in BASE_FILES + [T3_FILE] if not (MODEL_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Run python run.py --download first. Missing: " + ", ".join(missing))
    # Load on CPU first to avoid transient GPU allocation during checkpoint loading.
    model = ChatterboxMultilingualTTS.from_local(MODEL_DIR, device="cpu")
    if device != "cpu":
        for part in (model.t3, model.s3gen, model.ve):
            part.to(device)
        if model.conds is not None:
            model.conds.to(device)
        model.device = device
    return model


def generate_audio(rows):
    import torch
    import torchaudio
    import soundfile as sf
    device = DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu"
    if REFERENCE_AUDIO and not Path(REFERENCE_AUDIO).is_file():
        raise FileNotFoundError(REFERENCE_AUDIO)
    OUTPUT_DIR.mkdir(exist_ok=True)
    model = None
    try:
        model = load_model(device)
    except torch.cuda.OutOfMemoryError:
        if not CPU_FALLBACK:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        device = "cpu"
        model = load_model(device)
    for index, row in enumerate(rows):
        settings = {"model": MODEL_ID, "seed": SEED, "reference":
                    hashlib.sha256(Path(REFERENCE_AUDIO).read_bytes()).hexdigest() if REFERENCE_AUDIO else None}
        key = hashlib.sha256(json.dumps([row, settings], sort_keys=True).encode()).hexdigest()[:20]
        wav_path = OUTPUT_DIR / (key + ".wav")
        meta_path = OUTPUT_DIR / (key + ".json")
        if wav_path.exists() and meta_path.exists():
            continue
        while True:
            try:
                torch.manual_seed(SEED)
                with torch.inference_mode():
                    tts_input = row.get("tts_text") or row["prompt_text"]
                    wav = model.generate(tts_input, language_id="ar", audio_prompt_path=REFERENCE_AUDIO)
                break
            except torch.cuda.OutOfMemoryError:
                if device != "cuda" or not CPU_FALLBACK:
                    raise
                print("GPU memory exhausted; continuing on CPU.")
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                device = "cpu"
                model = load_model(device)
        wav = wav.detach().cpu().float()
        wav = torchaudio.functional.resample(wav, model.sr, 16000).mean(dim=0)
        if not torch.isfinite(wav).all() or wav.numel() == 0:
            raise ValueError("Invalid generated audio.")
        temporary = wav_path.with_suffix(".tmp.wav")
        sf.write(temporary, wav.numpy(), 16000, subtype="PCM_16")
        temporary.replace(wav_path)
        metadata = {**row, **settings, "audio_path": wav_path.name,
                    "review_status": "pending", "usage": "train_candidate",
                    "source_type": "synthetic", "device": device, "sample_rate": 16000,
                    "duration_seconds": wav.numel() / 16000}
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{index + 1}/{len(rows)}: {wav_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    rows = read_prompts()
    print(f"Selected {len(rows)} prompts. MAX_PROMPTS={MAX_PROMPTS}")
    if args.preview:
        return
    if args.download:
        download_models()
        return
    generate_audio(rows)


if __name__ == "__main__":
    main()
