# ESP32-S3 N16R8 Deployment (`arabic_cmd_esp32s3`)

Portable pure-C99 ESP-IDF v6.0.3 firmware for offline Egyptian Arabic smart-home command classification (`OK` / `CLARIFY` / `UNSUPPORTED`) exported from `encoder-seed37-20261127T141847360672Z`.

## Hardware Target
- **Module:** ESP32-S3-WROOM-1 **N16R8** (`16 MB` Flash, `8 MB` Octal PSRAM, `240 MHz` dual-core Xtensa LX7)
- **Weight Precision (`Kconfig`):**
  - **Default (`CONFIG_ARABIC_CMD_USE_INT8=y`):** `INT8` symmetric per-row weights + `float32` scales (~323 KiB weights)
  - **Optional (`CONFIG_ARABIC_CMD_USE_INT8=n`):** full `FP32` weights (~1.22 MiB weights)
- **Runtime Workspace:** `~102 KB` internal SRAM (`arabic_cmd_workspace_t`), zero per-inference `malloc`/`free`.

## Structure
- `components/arabic_cmd/` — reusable ESP-IDF component:
  - `arabic_cmd_norm.c`: UTF-8 `arabic-light-v1` normalizer (generated NFKC table, diacritic/tatweel strip, digit conversion, selective alef folding)
  - `arabic_cmd_bpe.c`: `Whitespace` pre-tokenizer + rank-ordered BPE (`373` vocab, `338` merges, `max_input_tokens=48`)
  - `arabic_cmd_model.c`: 2-layer Transformer Encoder (`d_model=128`, `heads=4`, `ff_dim=256`, `ReLU`, `LayerNorm`), masked mean pool, 4 heads, and schema/installation validator
  - `arabic_cmd_weights.c`: exported model weights, tables, and installation matrix
- `main/main.c` — runs golden self-test parity checks on boot (with `esp_timer` latency & RAM/PSRAM readout) and starts an interactive UART REPL.
- `partitions.csv` — 16 MB Flash layout (`4 MB` factory app + `~12 MB` storage).
- `wokwi.toml` & `diagram.json` — Wokwi configuration matching N16R8 (`flashSize: 16`, `psramSize: 8`, `psramType: octal`) + virtual microSD card.

## Re-export After Retraining
From the project root (`offline_model_v1`):
```powershell
.\.venv\Scripts\python.exe scripts/export_esp_idf.py
```

## Build & Flash (ESP-IDF v6.0.3)
From `deployment/`:
```powershell
. C:\Users\abdal\esp\v6.0.3\esp-idf\export.ps1
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash monitor
```

To switch between `INT8` and `FP32` weights:
```powershell
idf.py menuconfig   # Arabic Command Model -> Use INT8 symmetric per-row quantized weights
```

## Wokwi Simulation (Merged Binary)
Generate a single merged flash binary for Wokwi (`wokwi.toml`):
```powershell
esptool.py --chip esp32s3 merge_bin -o build/arabic_cmd_esp32s3_merged.bin --flash_mode dio --flash_freq 80m --flash_size 16MB 0x0 build/bootloader/bootloader.bin 0x8000 build/partition_table/partition-table.bin 0x10000 build/arabic_cmd_esp32s3.bin
```
