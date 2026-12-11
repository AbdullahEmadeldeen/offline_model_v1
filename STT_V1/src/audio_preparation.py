"""Small resumable TTS audition and PCM conversion; no automatic training approval."""
import asyncio
import hashlib
import importlib.metadata
import json
import math
import inspect
from pathlib import Path
import shutil
import struct
import subprocess
import wave
import tempfile
import uuid


class SpeechServiceError(RuntimeError):
    """A bounded speech request failed without producing usable audio."""


async def download_speech(text, voice, destination, config):
    import edge_tts
    from edge_tts.exceptions import NoAudioReceived
    from aiohttp import ClientError
    attempts = config.get('attempts', 2)
    if not isinstance(attempts, int) or not 1 <= attempts <= 3:
        raise ValueError('attempts must be between 1 and 3')
    retryable = (NoAudioReceived, ClientError, TimeoutError)
    incomplete = getattr(edge_tts.exceptions, 'IncompleteAudio', None)
    if incomplete is not None:
        retryable += (incomplete,)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # A fresh temporary file and Communicate instance are used for every attempt.
    with tempfile.TemporaryDirectory(prefix='tts-attempt-', dir=destination.parent) as temporary:
        for attempt in range(attempts):
            trial = Path(temporary) / f'{attempt}.mp3'
            kwargs = {'rate': config['rate']}
            if 'max_retries' in inspect.signature(edge_tts.Communicate).parameters:
                kwargs['max_retries'] = 0  # Avoid multiplying internal and outer retries.
            try:
                await asyncio.wait_for(edge_tts.Communicate(text, voice, **kwargs).save(str(trial)),
                                       config['timeout_seconds'])
                if not trial.is_file() or trial.stat().st_size == 0:
                    raise NoAudioReceived('The service returned an empty file')
                trial.rename(destination)
                return
            except retryable as exc:
                if attempt + 1 == attempts:
                    raise SpeechServiceError(f'{voice}: {type(exc).__name__}: {exc}') from exc
                await asyncio.sleep(min(config.get('retry_delay_seconds', 5) * 2 ** attempt, 30))


def ffmpeg_executable():
    command = shutil.which('ffmpeg')
    if command:
        return command
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError('Install STT_V1/requirements-audio.txt in the notebook kernel') from exc


def inspect_wav(path):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, 'NONE'):
            raise ValueError('Expected uncompressed mono 16000 Hz PCM16 WAV')
        n = wav.getnframes()
        raw = wav.readframes(n)
    if not n or len(raw) != n * 2:
        raise ValueError('Empty or truncated audio')
    samples = [sample[0] for sample in struct.iter_unpack('<h', raw)]
    peak = max(abs(v) for v in samples) / 32768
    rms = math.sqrt(sum(v*v for v in samples) / n) / 32768
    warnings = []
    if peak == 0:
        warnings.append('silent')
    if any(abs(v) >= 32767 for v in samples):
        warnings.append('possible_clipping')
    if n / 16000 > 10:
        warnings.append('longer_than_10_seconds')
    return {'sample_rate_hz': 16000, 'channels': 1, 'pcm_bits': 16,
            'duration_seconds': n / 16000, 'peak': peak, 'rms': rms, 'warnings': warnings}


def convert_to_wav(source, destination, executable=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == destination or destination.exists():
        raise FileExistsError('Keep originals and choose a new output path')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # No shell, gain normalization, trimming or time stretching.
    subprocess.run([executable or ffmpeg_executable(), '-nostdin', '-n', '-v', 'error',
                    '-i', str(source), '-vn', '-ac', '1', '-ar', '16000',
                    '-c:a', 'pcm_s16le', str(destination)], check=True, timeout=60,
                   capture_output=True)
    return inspect_wav(destination)


def select_audition(rows):
    # Small deliberately varied set, not the first N near-identical template rows.
    wanted = ['شغل نور الصالة', 'شغل النور في الصالة', 'متشغلش نور الصالة',
              'اطفيه', 'شغل جرس الصالة', 'خلي حرارة تكييف الصالة على اتنين وعشرين']
    by_text = {r['transcript']: r for r in rows}
    missing = [t for t in wanted if t not in by_text]
    if missing:
        raise ValueError(f'Missing audition prompts: {missing}')
    return [by_text[t] for t in wanted]


async def synthesize_audition(root, rows, config):
    """Send only the selected prompts to Edge TTS. Results remain audition-only."""
    import edge_tts
    root = Path(root).resolve()
    output = (root / config['output_root']).resolve()
    if not output.is_relative_to(root / 'data'):
        raise ValueError('Audio output must stay under STT_V1/data')
    if len(rows) > config['sample_prompts']:
        raise ValueError('Audition limit exceeded; do not bulk synthesize unreviewed text')
    ffmpeg = ffmpeg_executable()
    version = importlib.metadata.version('edge-tts')
    available = {v['ShortName'] for v in await asyncio.wait_for(edge_tts.list_voices(), config['timeout_seconds'])}
    if not set(config['voices']) <= available:
        raise ValueError('A configured voice is unavailable; inspect current voice list')
    output.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    unavailable_voices = set()
    for row in rows:
        for voice in config['voices']:
            if voice in unavailable_voices:
                continue
            tts_input = row.get('tts_text') or row['prompt_text']
            identity = {'prompt_id': row['prompt_id'], 'prompt_text': row['prompt_text'],
                        'tts_text': tts_input, 'transcript': row['transcript'],
                        'voice': voice, 'rate': config['rate'],
                        'provider': 'edge-tts', 'provider_version': version}
            recording_id = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
            sidecar = output / f'{recording_id}.json'
            wav = output / f'{recording_id}.wav'
            mp3 = output / f'{recording_id}.mp3'
            if sidecar.exists():
                record = json.loads(sidecar.read_text(encoding='utf-8'))
                if record['identity'] != identity or not wav.is_file():
                    raise ValueError(f'Inconsistent cached sample: {recording_id}')
                if hashlib.sha256(wav.read_bytes()).hexdigest() != record['audio_sha256']:
                    raise ValueError(f'Cached audio changed: {recording_id}')
                inspect_wav(wav)
                results.append(record)
                continue
            if mp3.exists() and mp3.stat().st_size == 0 and not wav.exists():
                # Preserve the legacy empty output rather than letting it block a retry.
                mp3.rename(mp3.with_name(mp3.name + '.empty-' + uuid.uuid4().hex))
            if mp3.exists() or wav.exists():
                raise FileExistsError(f'Incomplete prior sample {recording_id}; inspect before retrying')
            try:
                with tempfile.TemporaryDirectory(prefix='tts-sample-', dir=output) as temporary:
                    staged_mp3 = Path(temporary) / 'speech.mp3'
                    staged_wav = Path(temporary) / 'speech.wav'
                    await download_speech(tts_input, voice, staged_mp3, config)
                    quality = convert_to_wav(staged_mp3, staged_wav, ffmpeg)
                    staged_mp3.rename(mp3)
                    staged_wav.rename(wav)
            except SpeechServiceError as exc:
                failures.append({'prompt_id': row['prompt_id'], 'voice': voice, 'error': str(exc)})
                unavailable_voices.add(voice)  # Do not hammer a failing voice for every sentence.
                print(f'Skipping remaining requests for {voice}; see last_run.json.')
                continue
            record = {'recording_id': recording_id, 'identity': identity,
                      'audio_path': wav.relative_to(root / 'data').as_posix(),
                      'original_path': mp3.relative_to(root / 'data').as_posix(),
                      'prompt_id': row['prompt_id'], 'transcript': row['transcript'],
                      'speaker_id': 'tts_' + voice, 'source': 'tts', 'split': 'unassigned',
                      'usage': 'audition_only', 'review_status': 'pending',
                      'transcript_status': 'proposed_not_verified_against_audio',
                      'parent_recording_id': '', 'quality': quality,
                      'audio_sha256': hashlib.sha256(wav.read_bytes()).hexdigest()}
            sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            results.append(record)
            await asyncio.sleep(config.get('request_interval_seconds', 2))
    summary = {'completed': len(results), 'failures': failures,
               'voices_skipped_after_failure': sorted(unavailable_voices),
               'requested': len(rows) * len(config['voices'])}
    (output / 'last_run.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    if failures and not results:
        raise SpeechServiceError(
            'Neither configured voice produced usable audio. Details: ' + str(output / 'last_run.json') +
            '. Wait a few minutes and retry; test one voice on a different network if it persists.')
    if failures:
        print(f'Partial result: {len(results)} samples completed. Failed voices are logged in last_run.json.')
    return results
