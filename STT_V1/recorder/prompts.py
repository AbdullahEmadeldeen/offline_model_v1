"""Prompt loading and bucket-aware balanced random sentence selection."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

BUCKET_LABELS_AR: dict[str, str] = {
    "all": "🎲 الكل (متوازن تلقائياً)",
    "smart_home_commands": "🏠 أوامر المنزل الذكي",
    "general_egyptian": "💬 محادثة مصرية عامة",
    "negation_self_correction": "🚫 نفي وتصحيح ذاتي",
    "numbers_timing_queries": "🔢 أرقام وتوقيت وأسئلة",
    "routines_care_emergency": "🩺 روتين ورعاية وطوارئ",
    "confirmations_short": "✅ تأكيد وعبارات قصيرة",
    "individual_words": "🔤 كلمات منفردة",
    "vad_non_speech": "🔇 صمت وضوضاء (VAD)",
}


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    prompt_text: str
    family_id: str
    category: str
    collection_bucket: str = "smart_home_commands"
    tts_text: str = ""
    transcript: str = ""
    proposed_split: str = "train"
    acoustic_tags: str = ""
    is_non_speech: bool = False
    vad_label: str = ""
    duration_hint_sec: str = ""


def default_prompts_path() -> Path:
    """Prefer synced repo generated prompts when present; fall back to bundled prompts.csv."""
    here = Path(__file__).resolve().parent
    for candidate in (
        here.parent / "data" / "generated" / "prompts_draft.csv",
        here.parent / "STT_V1" / "data" / "generated" / "prompts_draft.csv",
    ):
        if candidate.exists():
            return candidate
    return here / "prompts.csv"


def default_vad_prompts_path() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (
        here.parent / "data" / "generated" / "vad_non_speech.csv",
        here.parent / "STT_V1" / "data" / "generated" / "vad_non_speech.csv",
    ):
        if candidate.exists():
            return candidate
    return here / "vad_non_speech.csv"


def _parse_bool(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes")


def load_prompts(
    csv_path: Path | None = None,
    include_vad: bool = True,
    vad_csv_path: Path | None = None,
) -> list[PromptItem]:
    """Load unique speech prompts (and optionally VAD non-speech items) from CSV."""
    path = csv_path or default_prompts_path()
    items: list[PromptItem] = []
    seen_ids: set[str] = set()

    def _read_csv(file_path: Path, force_non_speech: bool = False) -> None:
        if not file_path.exists():
            return
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                pid = (row.get("prompt_id") or "").strip()
                text = (row.get("prompt_text") or "").strip()
                if not pid or not text or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                is_ns = force_non_speech or _parse_bool(row.get("is_non_speech"))
                bucket = (row.get("collection_bucket") or ("vad_non_speech" if is_ns else "smart_home_commands")).strip()
                items.append(
                    PromptItem(
                        prompt_id=pid,
                        prompt_text=text,
                        family_id=(row.get("family_id") or "").strip(),
                        category=(row.get("category") or "").strip(),
                        collection_bucket=bucket,
                        tts_text=(row.get("tts_text") or text).strip(),
                        transcript=(row.get("transcript") or ("" if is_ns else text)).strip(),
                        proposed_split=(row.get("proposed_split") or "train").strip(),
                        acoustic_tags=(row.get("acoustic_tags") or "").strip(),
                        is_non_speech=is_ns,
                        vad_label=(row.get("vad_label") or "").strip(),
                        duration_hint_sec=(row.get("duration_hint_sec") or "").strip(),
                    )
                )

    _read_csv(path, force_non_speech=False)
    if include_vad and csv_path is None:
        _read_csv(vad_csv_path or default_vad_prompts_path(), force_non_speech=True)
    elif include_vad and vad_csv_path is not None:
        _read_csv(vad_csv_path, force_non_speech=True)

    if not items:
        raise ValueError(f"No prompts found in {path}")
    return items


def select_next_prompt(
    prompts: list[PromptItem],
    recorded_counts: Counter[str],
    session_seen_ids: set[str] | None = None,
    mode: str = "balanced_random",
    bucket_filter: str = "all",
    rng: random.Random | None = None,
) -> PromptItem:
    """Pick an under-recorded sentence, balancing across collection buckets and counts.

    - When bucket_filter == 'all', speech prompts are sampled with bucket-level
      coverage parity (least-covered proportion first) before picking from the
      lowest recording-count tier. VAD non-speech items remain selectable via
      bucket_filter='vad_non_speech' (or mixed occasionally if only VAD exists).
    """
    generator = rng or random.SystemRandom()
    seen = session_seen_ids or set()

    if bucket_filter and bucket_filter != "all":
        pool = [p for p in prompts if p.collection_bucket == bucket_filter]
        if not pool:
            pool = list(prompts)
    else:
        speech_pool = [p for p in prompts if not p.is_non_speech]
        pool = speech_pool if speech_pool else list(prompts)

    candidates = [p for p in pool if p.prompt_id not in seen]
    if not candidates:
        candidates = list(pool)

    if mode == "pure_random":
        return generator.choice(candidates)

    if bucket_filter == "all":
        by_bucket: dict[str, list[PromptItem]] = defaultdict(list)
        all_by_bucket: dict[str, list[PromptItem]] = defaultdict(list)
        for p in pool:
            all_by_bucket[p.collection_bucket].append(p)
        for p in candidates:
            by_bucket[p.collection_bucket].append(p)

        if len(by_bucket) > 1:
            # Pick the bucket with lowest average recordings per prompt in the pool
            def bucket_avg_recordings(b: str) -> float:
                b_items = all_by_bucket[b]
                return sum(recorded_counts.get(x.prompt_id, 0) for x in b_items) / max(1, len(b_items))

            min_avg = min(bucket_avg_recordings(b) for b in by_bucket)
            tied_buckets = [b for b in by_bucket if abs(bucket_avg_recordings(b) - min_avg) < 1e-6]
            chosen_bucket = generator.choice(tied_buckets)
            candidates = by_bucket[chosen_bucket]

    min_count = min(recorded_counts.get(p.prompt_id, 0) for p in candidates)
    lowest_tier = [p for p in candidates if recorded_counts.get(p.prompt_id, 0) <= min_count]
    return generator.choice(lowest_tier)
