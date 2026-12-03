# ESP32-S3 N16R8 Deployment (`arabic_cmd_esp32s3` — v1.2)

Portable pure-C99 ESP-IDF v6.0.3 firmware for offline Egyptian Arabic smart-home command classification (`OK` / `CLARIFY` / `UNSUPPORTED`, 5 heads: `status`, `action`, `device`, `room`, `number`) exported from `encoder-seed23-20261203T071133475122Z`, best checkpoint at epoch 13 (`val_loss=0.325926`), using dataset revision `encoder-v1.2-data2`.

## Hardware Target
- **Module:** ESP32-S3-WROOM-1 **N16R8** (`16 MB` Flash, `8 MB` Octal PSRAM, `240 MHz` dual-core Xtensa LX7)
- **Weight Precision (`Kconfig`):**
  - **Default (`CONFIG_ARABIC_CMD_USE_INT8=y`):** `INT8` symmetric per-row weights + `float32` scales/biases (`1,070,668` bytes / `~1.02 MiB`)
  - **Optional (`CONFIG_ARABIC_CMD_USE_INT8=n`):** full `FP32` weights (`4,129,740` bytes / `~3.94 MiB`). Weights alone nearly fill the current 4 MiB app partition; a future FP32 build may require a larger app partition. These sizes exclude code and tokenizer/normalizer tables.
- **Runtime Workspace:** `190,656` bytes (`~186.2 KiB`) internal SRAM (`arabic_cmd_workspace_t`), zero per-inference `malloc`/`free`.

## Structure
- `components/arabic_cmd/` — reusable ESP-IDF component:
  - `arabic_cmd_norm.c`: UTF-8 `arabic-light-v1` normalizer (`1,695` NFKC entries, diacritic/tatweel strip, digit conversion, selective alef folding)
  - `arabic_cmd_bpe.c`: `Whitespace` pre-tokenizer + rank-ordered BPE (`637` vocab, `591` merges, `max_input_tokens=48`)
  - `arabic_cmd_model.c`: 3-layer Transformer Encoder (`d_model=192`, `heads=6`, `ff_dim=384`, `ReLU`, `LayerNorm`), masked mean pool, 5 heads (`3, 6, 6, 10, 26`), and schema/number/installation/capability validator
  - `arabic_cmd_weights.c`: exported model weights, tables, installation matrix (`5×9`), and device capability/range tables
- `main/main.c` - runs 21 golden self-test parity checks on boot, including full token IDs, normalization and predictions, with precision-specific FP32/INT8 references (plus `esp_timer` latency & RAM/PSRAM readout), then starts an interactive UART REPL. Golden predictions are implementation references, not ground-truth accuracy labels.
- `export_manifest.json` - checkpoint, tokenizer, dataset and device hashes, dimensions, weight sizes and generated-file hashes.
- `golden/export_validation.json` - synthetic accuracy and quantization comparison; records which verification was actually performed.
- `partitions.csv` — 16 MB Flash layout (`4 MB` factory app + `~12 MB` storage).
- `wokwi.toml` & `diagram.json` — Wokwi configuration matching N16R8 (`flashSize: 16`, `psramSize: 8`, `psramType: octal`) + virtual microSD card.

## Re-export After Retraining
From the project root (`offline_model_v1`):
```powershell
.\.venv\Scripts\python.exe scripts/export_esp_idf.py
```

Automatic selection requires matching current data, tokenizer, labels and devices. To reproduce this export explicitly:
```powershell
.\.venv\Scripts\python.exe scripts/export_esp_idf.py --checkpoint artifacts/runs/encoder-seed23-20261203T071133475122Z/best.pt
.\.venv\Scripts\python.exe scripts/verify_esp_export.py
```
The verification script reads back the emitted C weight arrays and evaluates FP32 versus row-wise INT8 weight simulation. It does not invoke an ESP build or execute C. Use the project Python environment for consistent Unicode normalization tables.

## Validation of this revision

| Synthetic set | Examples | FP32 exact match | INT8 simulation exact match |
|---|---:|---:|---:|
| Test | 1800 | 90.17% | 90.00% |
| Development challenge | 80 | 90.00% | 90.00% |
| Coverage challenge | 243 | 70.78% | 70.78% |

INT8 changed 11 test predictions. No confidence gate is applied. On the test set, FP32 marked 69/540 negative examples executable and INT8 marked 70/540 executable (12.96%); on the coverage challenge, both marked 36/99 negatives executable (36.36%). This exceeds the configured 1% false-execution target. The export is updated for testing, but these results do not establish readiness for physical device control. Challenge data still requires human review; synthetic accuracy is not field accuracy.

No ESP build or flash was run for this update. Host C execution and on-device parity/latency remain unverified; existing binaries under `build/` are not evidence for this new export.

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
