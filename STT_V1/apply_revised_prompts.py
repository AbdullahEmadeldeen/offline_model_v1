"""Publish the project's revised CSV without changing its texts, IDs or splits."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import unicodedata

PROJECT = Path(r"D:\4th year\GRADUATION PROJECT\esp32-s3 sllm\offline_model_v1\STT_V1")
SPLITS = ("train", "val", "test")

def read_flag(value):
    if value not in ("False", "True"):
        raise ValueError(f"Expected True or False, got {value!r}")
    return value == "True"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def normalized(text):
    return " ".join("".join(c for c in unicodedata.normalize("NFKC", text)
                            if unicodedata.category(c) != "Mn" and c != "\u0640").split())

def as_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()

def as_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()

def build(root):
    raw = (root / "prompts_revised.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    alphabet = json.loads((root / "data/generated/alphabet_draft.json").read_text(encoding="utf-8"))
    letters = set(alphabet["tokens"][1:])
    ids, texts, groups = set(), set(), {}
    for line, row in enumerate(rows, 2):
        split = row["proposed_split"]
        text = row["transcript"]
        group = row["split_group"]
        if not group or split not in SPLITS or not row["prompt_id"] or not text.strip():
            raise ValueError(f"Missing or invalid entry on line {line}")
        if row["prompt_id"] in ids or normalized(text) in texts:
            raise ValueError(f"Repeated ID or transcript on line {line}")
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Group {group} crosses splits")
        if set(text) - letters or any(normalized(row[k]) != text for k in ("tts_text","prompt_text")):
            raise ValueError(f"Text or alphabet mismatch on line {line}")
        ids.add(row["prompt_id"])
        texts.add(normalized(text))
        for k in ("tts_allowed", "unseen_eval"):
            row[k] = read_flag(row[k])
        if row["unseen_eval"] != (split != "train") or (split != "train" and row["tts_allowed"]):
            raise ValueError(f"Invalid evaluation flags on line {line}")
    parts = {s:[r for r in rows if r["proposed_split"] == s] for s in SPLITS}
    tts = [r for r in parts["train"] if r["tts_allowed"]]
    if not all(parts.values()) or not tts:
        raise ValueError("Empty split or synthesis pool")
    full = as_lines(rows)
    synthetic = as_lines(tts)
    report = {
        "source":"prompts_revised.csv", "source_sha256":digest(raw),
        "speech_prompts":len(rows), "splits":{k:len(v) for k,v in parts.items()},
        "tts_eligible":len(tts), "categories":dict(Counter(r["category"] for r in rows)),
        "buckets":dict(Counter(r["collection_bucket"] for r in rows)),
        "duplicate_transcripts":0, "duplicate_ids":0, "cross_split_groups":0,
        "evaluation_in_tts":0, "audio_checked":False
    }
    files = {
        "data/generated/prompts_draft.csv":raw,
        "data/generated/prompts_draft.jsonl":full,
        "recorder/prompts.csv":raw,
        "NAMMA_colab/data/prompts_full.jsonl":synthetic,
        "NAMMA_colab/data/source.json":as_json({"source":"STT_V1/prompts_revised.csv (training, tts_allowed only)",
             "count":len(tts),"sha256":digest(synthetic),"source_sha256":digest(raw)}),
        "reports/revised_prompts_audit.json":as_json(report),
    }
    for split, group in parts.items():
        files[f"data/generated/{split}.jsonl"] = as_lines(group)
    return files, report

def replace_file(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def publish(root):
    root = root.resolve(strict=True)
    files, report = build(root)
    changed = {}
    for name, data in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"External destination {path}")
        prior = path.read_bytes() if path.exists() else None
        if prior != data:
            changed[name] = prior
    if not changed:
        print("Already synchronized.",report["splits"])
        return
    backup = root / "artifacts" / ("before_revised_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    for name, old in changed.items():
        if old is not None:
            replace_file(backup/name,old)
    written = []
    try:
        for name, old in changed.items():
            path = root/name
            if (path.read_bytes() if path.exists() else None) != old:
                raise RuntimeError(f"Another program updated {path}")
            replace_file(path, files[name])
            written.append(name)
        for name,data in files.items():
            if (root/name).read_bytes() != data:
                raise RuntimeError(f"Verification failed for {name}")
    except BaseException:
        for name in reversed(written):
            if changed[name] is None:
                (root/name).unlink(missing_ok=True)
            else:
                replace_file(root/name,changed[name])
        raise
    print("Verified",root)
    print("Recorder:",report["speech_prompts"],"NAMMA_colab:",report["tts_eligible"])
    print(report["splits"])
    print("Previous files:",backup)

if __name__ == "__main__":
    try:
        publish(PROJECT)
    except Exception as e:
        print("Cannot publish:",e)
        if sys.stdin.isatty():
            input("Press Enter to close.")
        raise
    if sys.stdin.isatty():
        input("Press Enter to close.")
