from collections import Counter
from pathlib import Path

from arabic_commands.datasets import read_jsonl
from arabic_commands.normalization import normalize
from arabic_commands.schema import load_capabilities, load_installations, validate_record
from arabic_commands.validate_data import RESERVED_TRAIN_PAIRS

ROOT = Path(__file__).resolve().parents[1]


def test_challenge_counts_and_labels():
    rows = read_jsonl(ROOT / "data/challenge/dev_challenge.jsonl") + read_jsonl(ROOT / "data/challenge/final_challenge.jsonl")
    counts = Counter(row["category"] for row in rows)
    assert set(counts) == {"independent", "held_out_combination", "stt_noise", "ambiguous_negative"}
    assert all(counts[category] >= 30 for category in counts)
    assert len({normalize(r["text"]) for r in rows}) == len(rows)
    devices_path = ROOT / "configs/devices.yaml"
    installations = load_installations(devices_path)
    capabilities = load_capabilities(devices_path)
    for row in rows:
        verdict = validate_record(row["target"], installations, capabilities)
        assert verdict.reason in ("EXECUTABLE", "NOT_INSTALLED", "CLARIFY", "UNSUPPORTED")
        if row["category"] == "held_out_combination":
            assert (row["target"]["device"], row["target"]["room"]) in RESERVED_TRAIN_PAIRS


def test_label_table_examples():
    rows = {normalize(r["text"]): r["target"] for r in read_jsonl(ROOT / "data/challenge/dev_challenge.jsonl")}
    assert rows[normalize("متشغلش نور المطبخ")]["status"] == "UNSUPPORTED"
    assert rows[normalize("نور المطبخ شغال؟")]["status"] == "UNSUPPORTED"
    assert rows[normalize("شغل نور المطبخ واطفي مروحة الصالة")]["status"] == "UNSUPPORTED"
    assert rows[normalize("شغل نور المطبخ بعد عشر دقايق")]["status"] == "UNSUPPORTED"
    assert rows[normalize("خلي إضاءة الصالة على خمسين في المية")]["status"] == "UNSUPPORTED"
    assert rows[normalize("شغل نور المكتب")]["status"] == "UNSUPPORTED"
    assert rows[normalize("شغل الغسالة في الصالة")]["status"] == "UNSUPPORTED"
    assert rows[normalize("علي الجرس في الصالة")]["status"] == "UNSUPPORTED"
    assert rows[normalize("افتح النور")]["status"] == "CLARIFY"
    assert rows[normalize("خلي تكييف أوضة 1 على 24")] == {
        "status": "OK",
        "action": "SET",
        "device": "AC",
        "room": "ROOM1",
        "number": 24,
    }


def test_generated_if_present_has_no_leakage():
    paths = [ROOT / "data/generated" / f"{split}.jsonl" for split in ("train", "val", "test")]
    if not all(path.exists() for path in paths):
        return
    rows = [read_jsonl(path) for path in paths]
    texts = [set(r["normalized_text"] for r in group) for group in rows]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
    family = {}
    for split, group in zip(("train", "val", "test"), rows):
        for row in group:
            assert family.setdefault(row["template_family"], split) == split
