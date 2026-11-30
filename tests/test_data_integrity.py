import json
from collections import Counter
from pathlib import Path

from arabic_commands.datasets import read_jsonl
from arabic_commands.normalization import normalize
from arabic_commands.schema import NEGATIVE_REASONS, load_installations, validate_record

ROOT = Path(__file__).resolve().parents[1]


def test_challenge_counts_and_labels():
    rows = read_jsonl(ROOT / "data/challenge/dev_challenge.jsonl") + read_jsonl(ROOT / "data/challenge/final_challenge.jsonl")
    counts = Counter(row["category"] for row in rows)
    assert set(counts) == {"independent", "held_out_combination", "stt_noise", "ambiguous_negative"}
    assert all(counts[category] >= 30 for category in counts)
    assert len({normalize(r["text"]) for r in rows}) == len(rows)
    installations = load_installations(ROOT / "configs/devices.yaml")
    for row in rows:
        verdict = validate_record(row["target"], installations)
        assert verdict.reason in ("EXECUTABLE", "NOT_INSTALLED", "CLARIFY", "UNSUPPORTED")
        if row["category"] == "held_out_combination":
            assert (row["target"]["device"], row["target"]["room"]) in {("FAN", "BEDROOM"), ("AC", "LIVING_ROOM")}


def test_label_table_examples():
    labels = {normalize(r["text"]): r["target"]["status"] for r in read_jsonl(ROOT / "data/challenge/dev_challenge.jsonl")}
    assert labels[normalize("متشغلش نور المطبخ")] == "UNSUPPORTED"
    assert labels[normalize("نور المطبخ شغال؟")] == "UNSUPPORTED"
    assert labels[normalize("شغل نور المطبخ واطفي مروحة الصالة")] == "UNSUPPORTED"
    assert labels[normalize("شغل نور المطبخ بعد عشر دقايق")] == "UNSUPPORTED"
    assert labels[normalize("خلي إضاءة الصالة على خمسين في المية")] == "UNSUPPORTED"
    assert labels[normalize("شغل نور المكتب")] == "UNSUPPORTED"
    assert labels[normalize("افتح النور")] == "CLARIFY"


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
