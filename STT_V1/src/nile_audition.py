"""NileTTS audition utilities. Heavy dependencies are imported only on generation."""
import hashlib
import json
from pathlib import Path
import sys
import wave


def select_prompts(root):
    root = Path(root)
    desired = json.loads((root / 'data/definitions/nile_audition_texts.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (root / 'data/generated/prompts_draft.jsonl').read_text(encoding='utf-8').splitlines()]
    indexed = {row['transcript']: row for row in rows}
    missing = [text for text in desired if text not in indexed]
    if missing:
        raise ValueError(f'Audition text is missing from the corpus: {missing}')
    if len(desired) != 20 or len(set(desired)) != 20:
        raise ValueError('The audition requires exactly 20 distinct sentences')
    return [indexed[text] for text in desired]


def check_reference(path):
    if not path:
        raise ValueError('Set REFERENCE_WAV to a clean Egyptian reference voice recording')
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with wave.open(str(path), 'rb') as audio:
        duration = audio.getnframes() / audio.getframerate()
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError('Use a mono PCM16 reference WAV')
        if not 6 <= duration <= 15:
            raise ValueError('For this trial, use a 6–15 second reference WAV')
        frames = audio.readframes(audio.getnframes())
        if not any(frames):
            raise ValueError('Reference audio is silent')
    return path


def download_and_load(root, reference):
    reference = check_reference(reference)
    if not (3, 10) <= sys.version_info[:2] < (3, 15):
        raise RuntimeError('Use a dedicated Python 3.11 or 3.12 kernel, not Python 3.15')
    from huggingface_hub import HfApi, snapshot_download
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    from audio_preparation import ffmpeg_executable
    ffmpeg_executable()  # Fail before downloading if conversion is unavailable.
    repo = 'KickItLikeShika/NileTTS-XTTS'
    revision = HfApi().model_info(repo).sha
    folder = Path(snapshot_download(repo, revision=revision,
        allow_patterns=['config.json', 'model.pth', 'vocab.json'],
        cache_dir=str(Path(root) / 'artifacts/nile_cache')))
    config = XttsConfig()
    config.load_json(str(folder / 'config.json'))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=str(folder / 'model.pth'),
                          vocab_path=str(folder / 'vocab.json'), use_deepspeed=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    with torch.inference_mode():
        conditioning, speaker = model.get_conditioning_latents(
            audio_path=[str(reference)], gpt_cond_len=6, max_ref_length=15, sound_norm_refs=False)
    return model, conditioning, speaker, {
        'model_repo': repo, 'model_revision': revision, 'device': device,
        'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
        'sample_rate_hz': config.audio.output_sample_rate}


def generate(root, selected, loaded):
    import numpy as np
    import torch
    import tempfile
    import importlib.metadata
    from audio_preparation import convert_to_wav, inspect_wav
    model, conditioning, speaker, metadata = loaded
    if len(selected) != 20:
        raise ValueError('This trial is limited to 20 prompts')
    settings = {'temperature': 0.7, 'language': 'ar', 'enable_text_splitting': False}
    results = []
    output = Path(root) / 'data/audio/nile_audition'
    output.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(selected):
        seed = 42 + index
        tts_input = row.get('tts_text') or row['prompt_text']
        identity = {**metadata, 'settings': settings, 'seed': seed,
                    'prompt_id': row['prompt_id'], 'prompt_text': row['prompt_text'],
                    'tts_text': tts_input, 'transcript': row['transcript'],
                    'coqui_version': importlib.metadata.version('coqui-tts'), 'torch_version': torch.__version__}
        rid = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        sidecar = output / f'{rid}.json'
        original, target = output / f'{rid}_original.wav', output / f'{rid}.wav'
        if sidecar.exists():
            record = json.loads(sidecar.read_text(encoding='utf-8'))
            if record['identity'] != identity or hashlib.sha256(target.read_bytes()).hexdigest() != record['audio_sha256']:
                raise ValueError(f'Cached sample mismatch: {rid}')
            inspect_wav(target)
            results.append(record)
            continue
        if original.exists() or target.exists():
            raise FileExistsError(f'Incomplete output requires inspection: {rid}')
        torch.manual_seed(seed)
        with torch.inference_mode():
            result = model.inference(text=tts_input, gpt_cond_latent=conditioning,
                                     speaker_embedding=speaker, **settings)
        samples = np.asarray(result['wav'], dtype=np.float32).reshape(-1)
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError(f'Invalid waveform: {rid}')
        clipped = bool(np.any(np.abs(samples) >= 1))
        pcm = (np.clip(samples, -1, 32767/32768) * 32768).round().astype('<i2')
        with tempfile.TemporaryDirectory(prefix='nile-', dir=output) as temporary:
            tmp_original, tmp_target = Path(temporary) / 'original.wav', Path(temporary) / 'working.wav'
            with wave.open(str(tmp_original), 'wb') as wav:
                wav.setparams((1, 2, metadata['sample_rate_hz'], 0, 'NONE', 'not compressed'))
                wav.writeframes(pcm.tobytes())
            quality = convert_to_wav(tmp_original, tmp_target)
            if clipped:
                quality['warnings'].append('source_waveform_clipped')
            tmp_original.rename(original)
            tmp_target.rename(target)
        record = {'recording_id': rid, 'identity': identity,
                  'audio_path': target.relative_to(Path(root) / 'data').as_posix(),
                  'original_path': original.relative_to(Path(root) / 'data').as_posix(),
                  'transcript': row['transcript'], 'review_status': 'pending',
                  'source': 'tts', 'usage': 'audition_only', 'split': 'unassigned',
                  'speaker_id': 'nile_' + metadata['reference_sha256'][:16],
                  'quality': quality, 'audio_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
        sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        results.append(record)
        print(f'Generated {index+1}/20: {rid}')
    return results
