"""Export trained Arabic Command Encoder, tokenizer, normalizer tables, and validator to C for ESP-IDF."""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabic_commands.inference import load_run, predict
from arabic_commands.normalization import VERSION, normalize
from arabic_commands.schema import ACTIONS, DEVICES, ROOMS, STATUSES, load_installations
from arabic_commands.tokenizer import encode, tokenizer_hash


DEFAULT_GOLDEN_INPUTS = [
    "شغل نور المطبخ",
    "اطفي لمبه الصاله",
    "ممكن تطفي المكيف بتاع الصالة",
    "شغل مروحة المطبخ",
    "افتح النور",
    "متشغلش نور المطبخ",
    "شغل نور المطبخ واطفي مروحة الصالة",
    "إضاءةُ  المَطْبَخ ـ ٢٤؟",
    "شغل نور المكتب",
    "عايز المروحة بتاعة الصالة تشتغل",
]


def select_best_encoder(root: Path) -> Path:
    tok_path = root / "artifacts/tokenizer.json"
    cur_hash = tokenizer_hash(tok_path)
    candidates: list[tuple[float, Path]] = []
    for ckpt in sorted((root / "artifacts/runs").glob("encoder-seed*/best.pt")):
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("tokenizer_hash") != cur_hash:
            continue
        hist_path = ckpt.parent / "history.json"
        best_val = min(r["val_loss"] for r in json.loads(hist_path.read_text(encoding="utf-8"))) if hist_path.exists() else float("inf")
        candidates.append((best_val, ckpt))
    if not candidates:
        raise FileNotFoundError("No encoder checkpoint matching artifacts/tokenizer.json")
    return min(candidates, key=lambda item: item[0])[1]


def _c_str_literal(text: str) -> str:
    raw = text.encode("utf-8")
    # Use 3-digit octal escapes (strictly 3 digits in C) to avoid greedy \xNN + hex-digit collisions.
    escaped = "".join(f"\\{b:03o}" if b < 0x20 or b >= 0x7F or b in (ord("\\"), ord('"')) else chr(b) for b in raw)
    return f'"{escaped}"'


def _build_nfkc_table() -> list[tuple[int, str]]:
    entries: list[tuple[int, str]] = []
    compat_spaces = {0x00A0, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000}
    for cp in range(0x00A0, 0x10000):
        ch = chr(cp)
        dec = unicodedata.normalize("NFKC", ch)
        if dec == ch:
            continue
        if (
            0x0600 <= cp <= 0x06FF
            or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF
            or 0xFF00 <= cp <= 0xFFEF
            or cp in compat_spaces
            or any(0x0600 <= ord(c) <= 0x06FF or c.isascii() for c in dec)
        ):
            entries.append((cp, dec))
    return entries


def _quantize_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx = np.max(np.abs(arr), axis=1, keepdims=True)
    scale = np.where(mx > 0.0, mx / 127.0, 1.0).astype(np.float32)
    qi = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return qi, scale.reshape(-1)


def _format_float_array(name: str, arr: np.ndarray, cols: int = 8) -> str:
    flat = arr.reshape(-1)
    lines = [f"const float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), cols):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + cols])
        comma = "," if i + cols < len(flat) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _format_i8_array(name: str, arr: np.ndarray, cols: int = 16) -> str:
    flat = arr.reshape(-1)
    lines = [f"const int8_t {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), cols):
        chunk = ", ".join(str(int(v)) for v in flat[i : i + cols])
        comma = "," if i + cols < len(flat) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _enum_idx(values: tuple[str, ...], val: str | None) -> int:
    if val is None:
        return len(values)
    return values.index(val)


def export_to_esp_idf(root: Path, checkpoint: Path, deployment_dir: Path) -> None:
    model, tok, state = load_run(root, checkpoint)
    if state["kind"] != "encoder":
        raise ValueError(f"Expected encoder checkpoint, got {state['kind']}")
    cfg = state["model_config"]
    max_input = int(state["max_input_tokens"])
    vocab = tok.get_vocab()
    vocab_size = tok.get_vocab_size()
    tok_json = json.loads((root / "artifacts/tokenizer.json").read_text(encoding="utf-8"))
    merges = tok_json["model"]["merges"]
    installations = load_installations(root / "configs/devices.yaml")

    comp_inc = deployment_dir / "components/arabic_cmd/include"
    comp_src = deployment_dir / "components/arabic_cmd/src"
    golden_dir = deployment_dir / "golden"
    for d in (comp_inc, comp_src, golden_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Resolve vocab single-codepoint entries (sorted by UTF-8 bytes for binary search) & merges into integer IDs.
    single_char_entries: list[tuple[bytes, str, int]] = []
    for token_str, tid in vocab.items():
        if token_str in ("[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"):
            continue
        if len(token_str) == 1:
            single_char_entries.append((token_str.encode("utf-8"), token_str, int(tid)))
    single_char_entries.sort(key=lambda item: item[0])

    merge_triples: list[tuple[int, int, int]] = []
    for entry in merges:
        left, right = entry.split(" ") if isinstance(entry, str) else entry
        merged = left + right
        merge_triples.append((int(vocab[left]), int(vocab[right]), int(vocab[merged])))

    nfkc_entries = _build_nfkc_table()

    # 2. Emit arabic_cmd_model.h (dimensions, NFKC table, vocab, merges, installation matrix)
    h_lines = [
        "#pragma once",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        f'#define ARABIC_CMD_RUN_NAME "{checkpoint.parent.name}"',
        f'#define ARABIC_CMD_NORM_VERSION "{VERSION}"',
        f"#define ARABIC_CMD_VOCAB_SIZE {vocab_size}",
        f"#define ARABIC_CMD_NUM_MERGES {len(merge_triples)}",
        f"#define ARABIC_CMD_NUM_SINGLE_CHARS {len(single_char_entries)}",
        f"#define ARABIC_CMD_NUM_NFKC {len(nfkc_entries)}",
        f"#define ARABIC_CMD_PAD_ID {tok.token_to_id('[PAD]')}",
        f"#define ARABIC_CMD_UNK_ID {tok.token_to_id('[UNK]')}",
        f"#define ARABIC_CMD_BOS_ID {tok.token_to_id('[BOS]')}",
        f"#define ARABIC_CMD_EOS_ID {tok.token_to_id('[EOS]')}",
        f"#define ARABIC_CMD_MAX_TOKENS {max_input}",
        f"#define ARABIC_CMD_D_MODEL {cfg['d_model']}",
        f"#define ARABIC_CMD_HEADS {cfg['heads']}",
        f"#define ARABIC_CMD_HEAD_DIM {cfg['d_model'] // cfg['heads']}",
        f"#define ARABIC_CMD_LAYERS {cfg['layers']}",
        f"#define ARABIC_CMD_FF_DIM {cfg['ff_dim']}",
        "#define ARABIC_CMD_LAYER_NORM_EPS 1.0e-5f",
        "",
        "typedef struct {",
        "    uint16_t cp;",
        "    const char *utf8;",
        "} arabic_cmd_nfkc_t;",
        "",
        "typedef struct {",
        "    const char *utf8;",
        "    uint16_t id;",
        "} arabic_cmd_char_vocab_t;",
        "",
        "typedef struct {",
        "    uint16_t left;",
        "    uint16_t right;",
        "    uint16_t merged;",
        "} arabic_cmd_bpe_merge_t;",
        "",
        "extern const arabic_cmd_nfkc_t g_arabic_cmd_nfkc[ARABIC_CMD_NUM_NFKC];",
        "extern const arabic_cmd_char_vocab_t g_arabic_cmd_char_vocab[ARABIC_CMD_NUM_SINGLE_CHARS];",
        "extern const arabic_cmd_bpe_merge_t g_arabic_cmd_merges[ARABIC_CMD_NUM_MERGES];",
        "extern const uint8_t g_arabic_cmd_installed[3][5];",
        "",
        "/* Weight tensor declarations (both INT8 and FP32 supported via ARABIC_CMD_USE_INT8) */",
        "#if ARABIC_CMD_USE_INT8",
        "extern const int8_t g_w_tokens_i8[ARABIC_CMD_VOCAB_SIZE * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_tokens[ARABIC_CMD_VOCAB_SIZE];",
        "extern const int8_t g_w_positions_i8[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_positions[ARABIC_CMD_MAX_TOKENS];",
        "extern const int8_t g_w_in_proj_i8[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_in_proj[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL];",
        "extern const int8_t g_w_out_proj_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_out_proj[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const int8_t g_w_lin1_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_lin1[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM];",
        "extern const int8_t g_w_lin2_i8[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_FF_DIM];",
        "extern const float g_s_lin2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const int8_t g_w_head0_i8[3 * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_head0[3];",
        "extern const int8_t g_w_head1_i8[3 * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_head1[3];",
        "extern const int8_t g_w_head2_i8[4 * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_head2[4];",
        "extern const int8_t g_w_head3_i8[6 * ARABIC_CMD_D_MODEL];",
        "extern const float g_s_head3[6];",
        "#else",
        "extern const float g_w_tokens_f32[ARABIC_CMD_VOCAB_SIZE * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_positions_f32[ARABIC_CMD_MAX_TOKENS * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_in_proj_f32[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_out_proj_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_lin1_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_lin2_f32[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL * ARABIC_CMD_FF_DIM];",
        "extern const float g_w_head0_f32[3 * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_head1_f32[3 * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_head2_f32[4 * ARABIC_CMD_D_MODEL];",
        "extern const float g_w_head3_f32[6 * ARABIC_CMD_D_MODEL];",
        "#endif",
        "extern const float g_b_in_proj[ARABIC_CMD_LAYERS][3 * ARABIC_CMD_D_MODEL];",
        "extern const float g_b_out_proj[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_b_lin1[ARABIC_CMD_LAYERS][ARABIC_CMD_FF_DIM];",
        "extern const float g_b_lin2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_w_norm1[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_b_norm1[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_w_norm2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_b_norm2[ARABIC_CMD_LAYERS][ARABIC_CMD_D_MODEL];",
        "extern const float g_b_head0[3];",
        "extern const float g_b_head1[3];",
        "extern const float g_b_head2[4];",
        "extern const float g_b_head3[6];",
        "",
    ]
    (comp_inc / "arabic_cmd_model.h").write_text("\n".join(h_lines), encoding="utf-8")

    # 3. Emit arabic_cmd_weights.c (tables + both INT8 and FP32 guarded by ARABIC_CMD_USE_INT8)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    c_lines = [
        '#include "arabic_cmd.h"',
        '#include "arabic_cmd_model.h"',
        "",
        "const arabic_cmd_nfkc_t g_arabic_cmd_nfkc[ARABIC_CMD_NUM_NFKC] = {",
    ]
    for cp, dec in nfkc_entries:
        c_lines.append(f"    {{0x{cp:04X}, {_c_str_literal(dec)}}},")
    c_lines.append("};")
    c_lines.append("")
    c_lines.append("const arabic_cmd_char_vocab_t g_arabic_cmd_char_vocab[ARABIC_CMD_NUM_SINGLE_CHARS] = {")
    for _, ch, tid in single_char_entries:
        c_lines.append(f"    {{{_c_str_literal(ch)}, {tid}}},")
    c_lines.append("};")
    c_lines.append("")
    c_lines.append("const arabic_cmd_bpe_merge_t g_arabic_cmd_merges[ARABIC_CMD_NUM_MERGES] = {")
    for left, right, merged in merge_triples:
        c_lines.append(f"    {{{left}, {right}, {merged}}},")
    c_lines.append("};")
    c_lines.append("")
    c_lines.append("const uint8_t g_arabic_cmd_installed[3][5] = {")
    for dev in DEVICES:
        flags = ", ".join("1" if room in installations[dev] else "0" for room in ROOMS)
        c_lines.append(f"    {{{flags}}}, /* {dev} */")
    c_lines.append("};")
    c_lines.append("")

    def stack_layers(suffix: str) -> np.ndarray:
        return np.stack([sd[f"blocks.layers.{i}.{suffix}"] for i in range(cfg["layers"])], axis=0)

    def emit_quant_pair(name_base: str, arr: np.ndarray) -> list[str]:
        qi, sc = _quantize_rows(arr)
        return [_format_i8_array(f"g_w_{name_base}_i8", qi), _format_float_array(f"g_s_{name_base}", sc)]

    def emit_layered_quant_pair(name_base: str, arr_3d: np.ndarray) -> list[str]:
        q_list, s_list = [], []
        for l in range(arr_3d.shape[0]):
            qi, sc = _quantize_rows(arr_3d[l])
            q_list.append(qi)
            s_list.append(sc)
        q_stack = np.stack(q_list, axis=0)
        s_stack = np.stack(s_list, axis=0)

        def fmt_2d_i8() -> str:
            out = [f"const int8_t g_w_{name_base}_i8[ARABIC_CMD_LAYERS][{q_stack.shape[1] * q_stack.shape[2]}] = {{"]
            for l in range(q_stack.shape[0]):
                flat = q_stack[l].reshape(-1)
                out.append("    {")
                for i in range(0, len(flat), 16):
                    chunk = ", ".join(str(int(v)) for v in flat[i : i + 16])
                    comma = "," if i + 16 < len(flat) else ""
                    out.append(f"        {chunk}{comma}")
                out.append("    }" + ("," if l + 1 < q_stack.shape[0] else ""))
            out.append("};")
            return "\n".join(out)

        def fmt_2d_scale() -> str:
            out = [f"const float g_s_{name_base}[ARABIC_CMD_LAYERS][{s_stack.shape[1]}] = {{"]
            for l in range(s_stack.shape[0]):
                flat = s_stack[l].reshape(-1)
                out.append("    {")
                for i in range(0, len(flat), 8):
                    chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + 8])
                    comma = "," if i + 8 < len(flat) else ""
                    out.append(f"        {chunk}{comma}")
                out.append("    }" + ("," if l + 1 < s_stack.shape[0] else ""))
            out.append("};")
            return "\n".join(out)

        return [fmt_2d_i8(), fmt_2d_scale()]

    def fmt_layered_f32(var_name: str, arr_3d: np.ndarray) -> str:
        inner = arr_3d[0].size
        out = [f"const float {var_name}[ARABIC_CMD_LAYERS][{inner}] = {{"]
        for l in range(arr_3d.shape[0]):
            flat = arr_3d[l].reshape(-1)
            out.append("    {")
            for i in range(0, len(flat), 8):
                chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + 8])
                comma = "," if i + 8 < len(flat) else ""
                out.append(f"        {chunk}{comma}")
            out.append("    }" + ("," if l + 1 < arr_3d.shape[0] else ""))
        out.append("};")
        return "\n".join(out)

    c_lines.append("#if ARABIC_CMD_USE_INT8")
    c_lines.extend(emit_quant_pair("tokens", sd["tokens.weight"]))
    c_lines.extend(emit_quant_pair("positions", sd["positions.weight"]))
    c_lines.extend(emit_layered_quant_pair("in_proj", stack_layers("self_attn.in_proj_weight")))
    c_lines.extend(emit_layered_quant_pair("out_proj", stack_layers("self_attn.out_proj.weight")))
    c_lines.extend(emit_layered_quant_pair("lin1", stack_layers("linear1.weight")))
    c_lines.extend(emit_layered_quant_pair("lin2", stack_layers("linear2.weight")))
    for h_idx in range(4):
        c_lines.extend(emit_quant_pair(f"head{h_idx}", sd[f"heads.{h_idx}.weight"]))
    c_lines.append("#else")
    c_lines.append(_format_float_array("g_w_tokens_f32", sd["tokens.weight"]))
    c_lines.append(_format_float_array("g_w_positions_f32", sd["positions.weight"]))
    c_lines.append(fmt_layered_f32("g_w_in_proj_f32", stack_layers("self_attn.in_proj_weight")))
    c_lines.append(fmt_layered_f32("g_w_out_proj_f32", stack_layers("self_attn.out_proj.weight")))
    c_lines.append(fmt_layered_f32("g_w_lin1_f32", stack_layers("linear1.weight")))
    c_lines.append(fmt_layered_f32("g_w_lin2_f32", stack_layers("linear2.weight")))
    for h_idx in range(4):
        c_lines.append(_format_float_array(f"g_w_head{h_idx}_f32", sd[f"heads.{h_idx}.weight"]))
    c_lines.append("#endif")
    c_lines.append("")

    # Always-FP32 biases and LayerNorm parameters
    c_lines.append(fmt_layered_f32("g_b_in_proj", stack_layers("self_attn.in_proj_bias")))
    c_lines.append(fmt_layered_f32("g_b_out_proj", stack_layers("self_attn.out_proj.bias")))
    c_lines.append(fmt_layered_f32("g_b_lin1", stack_layers("linear1.bias")))
    c_lines.append(fmt_layered_f32("g_b_lin2", stack_layers("linear2.bias")))
    c_lines.append(fmt_layered_f32("g_w_norm1", stack_layers("norm1.weight")))
    c_lines.append(fmt_layered_f32("g_b_norm1", stack_layers("norm1.bias")))
    c_lines.append(fmt_layered_f32("g_w_norm2", stack_layers("norm2.weight")))
    c_lines.append(fmt_layered_f32("g_b_norm2", stack_layers("norm2.bias")))
    for h_idx in range(4):
        c_lines.append(_format_float_array(f"g_b_head{h_idx}", sd[f"heads.{h_idx}.bias"]))
    (comp_src / "arabic_cmd_weights.c").write_text("\n".join(c_lines) + "\n", encoding="utf-8")

    # 4. Golden test cases (PyTorch FP32 reference)
    golden_records = []
    g_lines = [
        "#pragma once",
        '#include "arabic_cmd.h"',
        "",
        "typedef struct {",
        "    const char *input;",
        "    const char *expected_normalized;",
        "    int expected_status;",
        "    int expected_action;",
        "    int expected_device;",
        "    int expected_room;",
        "    bool expected_executable;",
        "    int expected_token_count;",
        "} arabic_cmd_golden_case_t;",
        "",
        f"#define ARABIC_CMD_NUM_GOLDEN {len(DEFAULT_GOLDEN_INPUTS)}",
        "",
        "static const arabic_cmd_golden_case_t g_arabic_cmd_golden[ARABIC_CMD_NUM_GOLDEN] = {",
    ]
    for text in DEFAULT_GOLDEN_INPUTS:
        rec, diag = predict(root, checkpoint, text)
        ids, _ = encode(tok, text, max_input)
        golden_records.append({"text": text, "normalized": diag["normalized_text"], "token_ids": ids, "record": rec, "validation_reason": diag["validation_reason"], "executable": diag["executable"]})
        g_lines.append(
            f"    {{{_c_str_literal(text)}, {_c_str_literal(diag['normalized_text'])}, "
            f"{_enum_idx(STATUSES, rec['status'])}, {_enum_idx(ACTIONS, rec['action'])}, "
            f"{_enum_idx(DEVICES, rec['device'])}, {_enum_idx(ROOMS, rec['room'])}, "
            f"{'true' if diag['executable'] else 'false'}, {len(ids)}}},"
        )
    g_lines.append("};")
    (comp_inc / "arabic_cmd_golden.h").write_text("\n".join(g_lines) + "\n", encoding="utf-8")
    (golden_dir / "golden_cases.json").write_text(json.dumps(golden_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {checkpoint.parent.name} to {deployment_dir} (vocab={vocab_size}, merges={len(merge_triples)}, nfkc={len(nfkc_entries)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "deployment")
    args = p.parse_args()
    ckpt = args.checkpoint or select_best_encoder(ROOT)
    export_to_esp_idf(ROOT, ckpt, args.out)
