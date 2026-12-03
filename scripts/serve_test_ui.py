"""Local HTTP server for manual testing of trained Arabic command models."""
from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabic_commands.encoder import Encoder
from arabic_commands.normalization import normalize
from arabic_commands.schema import HEAD_SIZES, canonical, load_capabilities, load_installations, validate_record
from arabic_commands.tokenizer import tokenizer_hash
from arabic_commands.inference import load_run, predict_decoder, predict_encoder


def select_best_checkpoint(root: Path, kind: str) -> Path | None:
    """Return the checkpoint matching the current tokenizer with lowest val_loss."""
    tok_path = root / "artifacts/tokenizer.json"
    if not tok_path.exists():
        return None
    current_hash = tokenizer_hash(tok_path)
    candidates: list[tuple[float, Path]] = []
    for ckpt in sorted((root / "artifacts/runs").glob(f"{kind}-seed*/best.pt")):
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("tokenizer_hash") != current_hash:
            continue
        history_path = ckpt.parent / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            best_val = min(row["val_loss"] for row in history)
        else:
            best_val = float("inf")
        candidates.append((best_val, ckpt))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def build_int8_encoder(fp32_model: Encoder, vocab_size: int, pad_id: int, cfg: dict, max_input_tokens: int, head_sizes: tuple[int, ...]) -> Encoder:
    """Create a symmetric per-row INT8-quantized copy matching the ESP32-S3 export."""
    q_sd = {}
    for k, v in fp32_model.state_dict().items():
        arr = v.detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 2 and "weight" in k:
            mx = np.max(np.abs(arr), axis=1, keepdims=True)
            scale = np.where(mx > 0.0, mx / 127.0, 1.0).astype(np.float32)
            qi = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            q_sd[k] = torch.from_numpy(qi.astype(np.float32) * scale)
        else:
            q_sd[k] = v.clone()
    q_model = Encoder(vocab_size, pad_id, cfg, max_input_tokens, head_sizes=head_sizes)
    q_model.load_state_dict(q_sd)
    q_model.eval()
    return q_model


class ModelRuntime:
    """Holds preloaded models, tokenizer, and mock household installation map."""

    def __init__(self, root: Path, encoder_ckpt: Path | None = None, decoder_ckpt: Path | None = None):
        self.root = root
        devices_path = root / "configs/devices.yaml"
        self.installations = load_installations(devices_path)
        self.capabilities = load_capabilities(devices_path)
        self.models: dict[str, dict] = {}
        for kind, ckpt in (("encoder", encoder_ckpt), ("decoder", decoder_ckpt)):
            chosen = ckpt or select_best_checkpoint(root, kind)
            if chosen is None:
                continue
            model, tokenizer, state = load_run(root, chosen)
            params = sum(p.numel() for p in model.parameters())
            self.models[kind] = {
                "base_kind": kind,
                "precision": "FP32",
                "run_name": chosen.parent.name,
                "checkpoint": str(chosen),
                "model": model,
                "tokenizer": tokenizer,
                "max_input_tokens": state["max_input_tokens"],
                "parameters": params,
            }
            self.predict_one(kind, "شغل نور المطبخ")
            if kind == "encoder":
                pad_id = tokenizer.token_to_id("[PAD]")
                head_sizes = tuple(state.get("head_sizes", HEAD_SIZES))
                q_model = build_int8_encoder(
                    model, tokenizer.get_vocab_size(), pad_id, state["model_config"], state["max_input_tokens"], head_sizes
                )
                self.models["encoder_int8"] = {
                    "base_kind": "encoder",
                    "precision": "INT8",
                    "run_name": f"{chosen.parent.name} [INT8]",
                    "checkpoint": str(chosen),
                    "model": q_model,
                    "tokenizer": tokenizer,
                    "max_input_tokens": state["max_input_tokens"],
                    "parameters": params,
                }
                self.predict_one("encoder_int8", "شغل نور المطبخ")
        if not self.models:
            raise FileNotFoundError("No checkpoints matching artifacts/tokenizer.json found in artifacts/runs/")

    def info(self) -> dict:
        return {
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "models": {
                kind: {
                    "run_name": entry["run_name"],
                    "precision": entry["precision"],
                    "parameters": entry["parameters"],
                    "max_input_tokens": entry["max_input_tokens"],
                }
                for kind, entry in self.models.items()
            },
        }

    def predict_one(self, kind: str, text: str) -> dict:
        if kind not in self.models:
            raise KeyError(f"Model '{kind}' is not loaded")
        entry = self.models[kind]
        predictor = predict_encoder if entry["base_kind"] == "encoder" else predict_decoder

        started = time.perf_counter()
        norm_text = normalize(text)
        raw, details = predictor(entry["model"], entry["tokenizer"], text, entry["max_input_tokens"])
        record = raw if raw is not None else canonical("UNSUPPORTED")
        verdict = validate_record(record, self.installations, self.capabilities)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return {
            "kind": kind,
            "precision": entry["precision"],
            "run_name": entry["run_name"],
            "normalized_text": norm_text,
            "token_count": len(details["offsets"]),
            "record": record,
            "executable": verdict.executable,
            "validation_reason": verdict.reason,
            "confidence": round(float(details["gate_score"]), 4),
            "head_probabilities": [round(float(x), 4) for x in details["head_max_probabilities"]]
            if "head_max_probabilities" in details
            else None,
            "generated_tokens": details.get("generated_tokens"),
            "inference_ms": round(elapsed_ms, 3),
        }

    def predict(self, text: str, target: str = "encoder_int8") -> dict:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Please enter an Arabic command to test.")
        if target == "fp32_vs_int8":
            kinds = [k for k in ("encoder", "encoder_int8") if k in self.models]
        elif target == "both":
            kinds = [k for k in ("encoder", "decoder") if k in self.models]
        elif target == "all":
            kinds = [k for k in ("encoder_int8", "encoder", "decoder") if k in self.models]
        elif target in self.models:
            kinds = [target]
        else:
            raise ValueError(f"Requested model '{target}' is not available.")
        return {"input": text, "results": [self.predict_one(kind, cleaned) for kind in kinds]}


def make_handler(runtime: ModelRuntime, html_path: Path):
    class TestUIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self._send_json(HTTPStatus.NO_CONTENT, {})

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html", "/test_model.html"):
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/info":
                self._send_json(HTTPStatus.OK, runtime.info())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                data = json.loads(raw_body.decode("utf-8"))
                result = runtime.predict(str(data.get("text", "")), str(data.get("model", "encoder")))
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            return

    return TestUIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve simple manual test UI for trained Arabic command models.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--encoder", type=Path, default=None)
    parser.add_argument("--decoder", type=Path, default=None)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    runtime = ModelRuntime(ROOT, args.encoder, args.decoder)
    html_path = ROOT / "test_model.html"
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime, html_path))
    url = f"http://{args.host}:{args.port}/"
    print(f"Loaded models: {list(runtime.models.keys())}")
    for kind, meta in runtime.info()["models"].items():
        print(f"  {kind}: {meta['run_name']} ({meta['parameters']:,} params)")
    print(f"Test UI ready at {url}  (Press Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
