"""Generate review-only Egyptian speech on Google Colab from the complete STT prompt snapshot."""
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


def generate_audio(rows):
    """Synthesize mono 16 kHz PCM16 WAVs and JSON metadata for the selected prompts, skipping completed pairs."""
    import torch
    import torchaudio
    import soundfile as sf

    output_dir = Path(OUTPUT_DIR)
    device = DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu"
    reference_path = Path(REFERENCE_AUDIO) if REFERENCE_AUDIO else None
    if reference_path and not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest() if reference_path else None

    output_dir.mkdir(parents=True, exist_ok=True)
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

    generated = 0
    skipped = 0
    total = len(rows)

    for index, row in enumerate(rows):
        settings = {"model": MODEL_ID, "seed": SEED, "reference": reference_hash}
        key = hashlib.sha256(json.dumps([row, settings], sort_keys=True).encode()).hexdigest()[:20]
        wav_path = output_dir / (key + ".wav")
        meta_path = output_dir / (key + ".json")
        if wav_path.exists() and meta_path.exists():
            skipped += 1
            continue

        while True:
            try:
                torch.manual_seed(SEED)
                with torch.inference_mode():
                    wav = model.generate(
                        row["prompt_text"],
                        language_id="ar",
                        audio_prompt_path=str(reference_path) if reference_path else None,
                    )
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
        print(f"{index + 1}/{total}: {wav_path.name} ({metadata['duration_seconds']:.2f}s)", flush=True)

    print(f"Done. Generated: {generated}, Skipped existing: {skipped}, Total selected: {total}")


def main():
    global MAX_PROMPTS, START_INDEX, DEVICE, REFERENCE_AUDIO, MODEL_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--reference-audio", type=str, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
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

    rows = read_prompts()
    print(f"Selected {len(rows)} prompts. MAX_PROMPTS={MAX_PROMPTS}, START_INDEX={START_INDEX}")
    if args.preview:
        return
    if args.download:
        download_models()
        return
    generate_audio(rows)


if __name__ == "__main__":
    main()
