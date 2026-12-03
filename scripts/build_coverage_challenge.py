"""Create deterministic coverage fixtures, NOT an independent final benchmark.

Uses a separate set of hand-specified sentence forms. No model predictions or
training examples are read. A native speaker still needs to review the labels.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.data_contract import NUMBER_WORDS
from arabic_commands.normalization import normalize
from arabic_commands.schema import canonical


def build(root: Path) -> list[dict]:
    rows = []
    frozen = {normalize(json.loads(line)["text"])
              for name in ("dev_challenge", "final_challenge")
              for line in (root / "data/challenge" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    def add(text, target, category, reason=None):
        normalized = normalize(text)
        if normalized in frozen:
            return
        frozen.add(normalized)
        rows.append({"id": "coverage-" + hashlib.sha256(normalized.encode()).hexdigest()[:16],
                     "text": text, "target": target, "category": category, "reason": reason,
                     "source": "Codex-authored; pending human review", "review_status": "pending",
                     "benchmark_role": "development_coverage"})

    devices = {"LIGHT": "مستوى النور", "FAN": "سرعة المروحة", "AC": "درجة حرارة التكييف", "TV": "صوت التلفزيون"}
    for dev, subject in devices.items():
        for number in (range(16, 31) if dev == "AC" else range(1, 11)):
            for value in (str(number), NUMBER_WORDS[number][0]):
                add(f"لو مفيش مانع خلي {subject} في اوضة رقم اتنين على {value}",
                    canonical("OK", "SET", dev, "ROOM2", number), "numeric_coverage")
        for action, verb in (("INCREASE", "ارفع"), ("DECREASE", "قلل")):
            for room, name in (("ROOM3", "غرفة رقم تلاتة"), ("BEDROOM", "اوضه النوم"), ("LIVING_ROOM", "الصاله")):
                add(f"محتاج منك دلوقتي {verb} {subject} في {name} دلوقتي", canonical("OK", action, dev, room), "relative_coverage")
        for value in ([0, 15, 31, 99] if dev == "AC" else [0, 11, 31, 99]):
            for surface in (str(value), NUMBER_WORDS[value][0]):
                add(f"لو سمحت يا مساعد ظبط {subject} في الصاله على {surface}", canonical("UNSUPPORTED"), "invalid_numeric", "setting")

    for dev, subject in {"LIGHT": "النور", "FAN": "المروحة", "AC": "التكييف", "TV": "التلفزيون", "BELL": "الجرس"}.items():
        for room, name in (("ROOM1", "اوضة رقم واحد"), ("KITCHEN", "المطبخ"), ("LIVING_ROOM", "الصالة")):
            add(f"عاوزك يا مساعد تشغل {subject} في {name}", canonical("OK", "TURN_ON", dev, room), "onoff_coverage")
            add(f"يا مساعد تقدر توقف {subject} في {name} حالا", canonical("OK", "TURN_OFF", dev, room), "onoff_coverage")
        for text, reason in [
            (f"لو سمحت ما تشغلش {subject} بالمطبخ", "negation"),
            (f"انا مش طالب منك تفتح {subject} في الصالة", "negation"),
            (f"عايز اعرف اذا كان {subject} في الصالة شغال", "question"),
            (f"هو ليه {subject} في الصالة مطفي", "question"),
            (f"شغل {subject} في الصالة وكمان نور الحمام", "multiple"),
            (f"طفي {subject} في الصالة وافتح نور اوضة النوم", "multiple"),
            (f"افتح {subject} في الصالة بعد خمس دقايق", "timing"),
            (f"اقفل {subject} في الصالة لما الساعة تبقى تسعة", "timing"),
            (f"شغل {subject} في اوضة رقم تسعة", "unknown"),
            (f"طفي {subject} في الجنينة", "unknown"),
            (f"يا مساعد محتاجك تشغل {subject}", "clarify"),
            (f"تقدر توقف {subject} في الاوضة لو سمحت", "clarify"),
        ]:
            add(text, canonical("CLARIFY" if reason == "clarify" else "UNSUPPORTED"), "negative_coverage", reason)
    for text in ("خلي التكييف في المطبخ على", "علي التكييف في اوضة رقم تلاتة", "قلل التكييف في اوضة رقم واحد"):
        add(text, canonical("CLARIFY"), "negative_coverage", "clarify")
    for text in ("خلي صوت التلفزيون في الصالة على اتنين ونص", "خلي التكييف في الصالة على سالب اتنين", "غير لون النور في الصالة للاخضر", "غير قناة التلفزيون في المطبخ على خمسة"):
        add(text, canonical("UNSUPPORTED"), "negative_coverage", "setting")
    return rows


if __name__ == "__main__":
    destination = ROOT / "data/challenge/coverage_challenge.jsonl"
    rows = build(ROOT)
    destination.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} development coverage fixtures; human review pending")
