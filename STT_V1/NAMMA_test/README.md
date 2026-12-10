# NAMAA Egyptian TTS test on Windows 11

Full snapshot: 3,491 prompts from STT_V1/data/generated/prompts_draft.jsonl.
No sampling, shortening, text rewriting or training is performed.
This folder can be copied independently to your laptop.

## Setup (PowerShell in this folder)

Install Python 3.11 (64 bit) and a recent NVIDIA driver first.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --download
.\.venv\Scripts\python.exe run.py
```

Edit MAX_PROMPTS at the top of run.py: None selects all 3491; an integer
selects that many. START_INDEX allows an offset. The notebook is an optional
alternative; select the same virtual environment as its kernel.
Use --preview to check selection without importing torch or downloading weights.

## Downloads and memory

The Egyptian T3 checkpoint is approximately 2.14 GB. Required base assets add
approximately 1.07 GB, for approximately 3.2 GB total. Download script fetches
only the Egyptian T3 and the original Chatterbox support assets; it does not
fetch the duplicate model.safetensors or the original base T3 checkpoint.
Python/CUDA dependencies and generated audio require additional disk space;
allow at least 15 GB free for setup, plus output audio. Mono PCM16 at 16 kHz
uses approximately 32 KB/second. The download command does not generate audio.

RTX 3050 Ti 4 GB is tight for this model. Processing is sequential, CPU-first
checkpoint loading reduces transient GPU memory, and CUDA OOM retries on CPU.
GPU success/speed is not guaranteed. CPU fallback can be slow and requires
sufficient system RAM (16 GB recommended). No unverified FP16 conversion is used.

## Outputs and review

output/ contains mono 16 kHz PCM16 WAV and matching JSON metadata with exact
prompt text and canonical transcript. Completed WAV/JSON pairs are skipped on
restart. Set a new OUTPUT_DIR after changing model files or generation code.
An optional REFERENCE_AUDIO path selects a clean Egyptian speaker reference.
The default uses the bundled base voice conditioning with Egyptian T3 weights.
All clips are pending human review and train candidates only. Check pronunciation,
numbers, missing words and repeated speech before including clips in STT training.
Keep validation/test real-only. No audio is generated during folder preparation.

## Verification and sources

Preparation validated the complete snapshot, unique IDs, Python syntax and preview.
Full dependency installation and GPU inference have not been executed here.

- https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS
- https://huggingface.co/ResembleAI/chatterbox
- https://pypi.org/project/chatterbox-tts/0.1.7/
