# NAMAA Egyptian TTS on Google Colab

Standalone Colab-ready copy of `STT_V1/NAMMA_test`, using the full 3,491-prompt
snapshot from `STT_V1/data/generated/prompts_draft.jsonl` (with Egyptian Arabic
تشكيل on `prompt_text` and multi-voice auto-switching).
No sampling, shortening, text rewriting or training is performed.

## How to run on Google Colab

1. In Colab, set **Runtime -> Change runtime type -> GPU** (e.g., T4, L4, or A100).
2. Open `NAMMA_colab.ipynb` in Google Colab in either of two ways:
   - **From GitHub:** `File -> Open notebook -> GitHub` and select `STT_V1/NAMMA_colab/NAMMA_colab.ipynb` (the setup cell automatically clones the repo if `run.py` is not already in the Colab directory).
   - **From Google Drive:** Upload this entire `NAMMA_colab/` folder to `MyDrive/NAMMA_colab` and open `NAMMA_colab.ipynb` with Google Colab.
3. Run the cells in order:
   - Cell 1 mounts Google Drive (optional, enabled by default so `models/`, `voices/`, and `output/` persist across disconnects) and locates or clones `NAMMA_colab`.
   - Cell 2 installs `requirements.txt` (`torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `torchaudio==2.6.0+cu124`, `chatterbox-tts==0.1.7`, `soundfile`, `huggingface-hub`, `edge-tts`). If Colab asks to restart the runtime after updating `numpy` or `torch`, click **Restart session** and continue from Cell 1.
   - Cell 3 configures `MAX_PROMPTS`, `START_INDEX`, `MULTI_VOICE`, `VOICE_SWITCH_MODE`, `REFERENCE_AUDIO`, `DEVICE`, and previews the selected prompts.
   - Cell 4 downloads the checkpoints (~3.2 GB total) and prepares the voice pool.
   - Cell 5 generates mono 16 kHz PCM16 WAVs + matching JSON metadata while auto-switching voices.
   - Cell 6 lets you listen to generated samples inline (showing each clip's `voice`) and Cell 7 optionally zips `output/` for download.

## Multiple voices and auto-switching

When `MULTI_VOICE = True` and `REFERENCE_AUDIO = None` (default):
- `run.py` caches speaker `Conditionals` once per voice and switches automatically between prompts without reloading audio each step.
- By default, `AUTO_BOOTSTRAP_VOICES = True` creates 4 Egyptian reference clips in `VOICES_DIR` (`egyptian_female_salma`, `egyptian_female_warm`, `egyptian_male_shakir`, `egyptian_male_deep`) alongside the built-in `default_male` voice (`conds.pt`).
- You can also drop any clean 5–15s Egyptian speaker `.wav`/`.mp3`/`.flac`/`.ogg` clips into `VOICES_DIR` (`MyDrive/NAMMA_colab/voices/`) and they will automatically join the rotation.
- `VOICE_SWITCH_MODE = "round_robin"` cycles evenly through all voices; `"seeded"` assigns a deterministic voice per `prompt_id`.

## CLI usage (inside Colab terminal or `!` cell)

```bash
python run.py --preview
python run.py --download
python run.py --bootstrap-voices
python run.py --max-prompts 10
python run.py --voice-mode seeded
python run.py
```

## Resuming and persistence

- Completed `.wav` + `.json` pairs in `output/` are skipped automatically on restart, and writes use temporary files before renaming so interrupted runs do not leave partial outputs.
- Each output filename hash includes the prompt and selected voice (`settings["voice"]`), and `"voice"` is recorded in the JSON sidecar.
- When `USE_GOOGLE_DRIVE = True` in `NAMMA_colab.ipynb`, `models/`, `voices/`, and `output/` are stored under `/content/drive/MyDrive/NAMMA_colab/` so your downloads and generated clips survive Colab disconnects.
- All clips are `review_status: "pending"` and `usage: "train_candidate"` only. Keep validation/test splits real-only.

## Sources

- https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS
- https://huggingface.co/ResembleAI/chatterbox
- https://pypi.org/project/chatterbox-tts/0.1.7/
