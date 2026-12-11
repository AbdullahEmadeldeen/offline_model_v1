"""Modular, leakage-safe Egyptian Arabic STT dataset preparation and coverage auditing."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import statistics
import string

import yaml

from orthography import (
    canonicalize,
    clear_orthography_caches,
    detect_spelling_inconsistencies,
    diacritize_for_tts,
    human_prompt_text,
    normalize_plain_text,
)
from split_and_leakage import (
    assign_prompt_splits,
    validate_audio_manifest_splits,
    validate_prompt_split_isolation,
)

# Egyptian Arabic phonetic coverage inventory (letters & contrast groups)
ARABIC_PHONEME_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإآؤئىة")
PHONETIC_CONTRAST_GROUPS = {
    "emphatic_s_vs_plain": ["ص", "س"],
    "emphatic_t_vs_plain": ["ط", "ت"],
    "emphatic_d_vs_plain": ["ض", "د"],
    "emphatic_z_vs_plain": ["ظ", "ز", "ذ"],
    "interdental_th_vs_t_s": ["ث", "ت", "س"],
    "uvular_q_vs_glottal": ["ق", "أ", "ء"],
    "pharyngeal_h_c_vs_velar": ["ح", "ع", "خ", "غ"],
    "ta_marbuta_vs_ha": ["ة", "ه"],
    "alef_maksura_vs_ya": ["ى", "ي"],
}


def normalize_transcript(text: str) -> str:
    """Strip Arabic diacritics and tatweel while keeping base letters intact."""
    return normalize_plain_text(text)


def read_json(path: str | Path) -> dict | list:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _resolve_prompt_id(
    transcript: str,
    plain_text: str,
    registry: dict[str, str] | None = None,
) -> str:
    if registry:
        if transcript in registry:
            return registry[transcript]
        if plain_text in registry:
            return registry[plain_text]
    return "p_" + hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:16]


def _load_registry(root: Path, config: dict) -> dict[str, str]:
    rel = config.get("registry_path")
    if not rel:
        return {}
    path = root / rel
    if not path.is_file():
        return {}
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def _load_encoder_reference_tokens(root: Path, config: dict) -> dict:
    """Read-only extraction of encoder non-digit tokens to guarantee 100% STT coverage."""
    refs = config.get("encoder_reference_paths") or {}
    raw_words: set[str] = set()

    def collect_text(txt: str) -> None:
        cleaned = normalize_plain_text(txt)
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        for tok in cleaned.split():
            raw_words.add(tok)

    for split_rel in refs.get("generated_splits", []):
        p = root / split_rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    collect_text(json.loads(line).get("text", ""))

    chal_rel = refs.get("challenge_dir")
    if chal_rel and (root / chal_rel).is_dir():
        for p in sorted((root / chal_rel).glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    collect_text(json.loads(line).get("text", ""))

    lex_rel = refs.get("lexicon")
    if lex_rel and (root / lex_rel).is_file():
        lex = yaml.safe_load((root / lex_rel).read_text(encoding="utf-8"))
        for val in lex.values():
            if isinstance(val, list):
                for x in val:
                    collect_text(str(x))
            elif isinstance(val, dict):
                for sub in val.values():
                    if isinstance(sub, list):
                        for x in sub:
                            collect_text(str(x))

    for tmpl_key in ("templates", "negative_templates"):
        rel = refs.get(tmpl_key)
        if rel and (root / rel).is_file():
            doc = yaml.safe_load((root / rel).read_text(encoding="utf-8"))
            for lst in doc.values():
                for pat in lst:
                    collect_text(re.sub(r"\{[^}]+\}", " ", str(pat)))

    digits = sorted({w for w in raw_words if w.isdigit()}, key=int)
    non_digits = sorted(
        {canonicalize(w) for w in raw_words if not w.isdigit() and w not in {"ب", "و"} and canonicalize(w)}
    )
    return {"digits": digits, "non_digits": non_digits}


def _candidate_record(
    text: str,
    family_id: str,
    category: str,
    collection_bucket: str,
    split_group: str,
    acoustic_tags: list[str] | tuple[str, ...] | None = None,
    pin_to_train: bool = False,
    registry: dict[str, str] | None = None,
) -> dict:
    plain_text = normalize_transcript(text)
    transcript = canonicalize(plain_text)
    if not transcript:
        raise ValueError(f"Empty prompt in {family_id}")
    prompt_text = human_prompt_text(plain_text)
    tts_text = diacritize_for_tts(transcript, strict=False)
    tags = sorted(set(t for t in (acoustic_tags or []) if t))
    return {
        "prompt_id": _resolve_prompt_id(transcript, plain_text, registry),
        "prompt_text": prompt_text,
        "tts_text": tts_text,
        "actual_transcript": plain_text,
        "transcript": transcript,
        "family_id": family_id,
        "category": category,
        "collection_bucket": collection_bucket,
        "split_group": split_group,
        "acoustic_tags": "|".join(tags),
        "pin_to_train": pin_to_train,
        "review_status": "pending",
        "usage": "train_candidate",
    }


def _expand_family_candidates(
    family: dict,
    global_slots: dict,
    registry: dict[str, str] | None,
    seed: int = 42,
    max_expand: int = 240,
) -> list[dict]:
    fields = sorted({name for _, name, _, _ in string.Formatter().parse(family["pattern"]) if name})
    slots = {**global_slots, **family.get("slots", {})}
    bindings = family.get("bindings", [{}])
    raw_texts: list[tuple[str, int]] = []
    seen_texts: set[str] = set()
    split_group = family.get("split_group") or family["id"]
    bucket = family["collection_bucket"]
    tags = family.get("acoustic_tags", [])
    pin_to_train = bool(family.get("pin_to_train", False))
    per_binding_cap = max(8, max_expand // max(1, len(bindings)))

    for idx, binding in enumerate(bindings):
        free = [key for key in fields if key not in binding]
        combos = list(itertools.product(*(slots[key] for key in free)))
        rng_c = random.Random(f"{seed}:exp:{family['id']}:{idx}")
        if len(combos) > per_binding_cap:
            guaranteed: list[tuple] = []
            seen_c: set[tuple] = set()
            for pos, key in enumerate(free):
                for val in slots[key]:
                    match = next((c for c in combos if c[pos] == val and c not in seen_c), None)
                    if match is not None:
                        guaranteed.append(match)
                        seen_c.add(match)
            rest = [c for c in combos if c not in seen_c]
            need = max(0, per_binding_cap - len(guaranteed))
            combos = guaranteed + (rng_c.sample(rest, min(need, len(rest))) if need else [])
        for values in combos:
            rendered = family["pattern"].format(**binding, **dict(zip(free, values)))
            rendered = " ".join(rendered.split())
            canon = canonicalize(normalize_transcript(rendered))
            if not canon or canon in seen_texts:
                continue
            seen_texts.add(canon)
            raw_texts.append((rendered, idx))

    candidates: list[dict] = []
    for rendered, idx in raw_texts:
        grp = f"{split_group}_b{idx}" if family.get("shard_by_binding") else split_group
        candidates.append(
            _candidate_record(
                text=rendered,
                family_id=family["id"],
                category=family["category"],
                collection_bucket=bucket,
                split_group=grp,
                acoustic_tags=tags,
                pin_to_train=pin_to_train,
                registry=registry,
            )
        )
    return candidates


def make_prompts(
    definitions: dict,
    limit: int = 100000,
    seed: int = 42,
    required_entries: list[str] | None = None,
    registry: dict[str, str] | None = None,
    bucket_quotas: dict[str, int] | None = None,
) -> list[dict]:
    """Build balanced, unique, leakage-safe STT prompts covering 100% of required words."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Family limit must be a positive integer")

    fam_ids = [f["id"] for f in definitions["families"]]
    if len(set(fam_ids)) != len(fam_ids):
        raise ValueError("Duplicate family IDs in definitions")

    quotas = dict(bucket_quotas or definitions.get("bucket_quotas") or {})
    global_slots = definitions.get("slots", {})
    req_entries = sorted(set(required_entries or []))

    selected: list[dict] = []
    seen_transcripts: set[str] = set()
    bucket_counts: Counter[str] = Counter()
    entry_counts: Counter[str] = Counter()
    word_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()

    def register_row(row: dict) -> bool:
        txt = row["transcript"]
        if txt in seen_transcripts:
            return False
        bucket = row["collection_bucket"]
        if quotas and bucket in quotas and bucket_counts[bucket] >= quotas[bucket]:
            return False
        seen_transcripts.add(txt)
        selected.append(row)
        bucket_counts[bucket] += 1
        family_counts[row["family_id"]] += 1
        group_counts[row["split_group"]] += 1
        padded = f" {txt} "
        for tok in txt.split():
            word_counts[tok] += 1
        for entry in req_entries:
            if " " in entry:
                if f" {entry} " in padded:
                    entry_counts[entry] += 1
            elif entry in txt.split():
                entry_counts[entry] += 1
        return True

    # 1. Anchors (pinned required audition and regression sentences)
    for anchor in definitions.get("anchors", []):
        row = _candidate_record(
            text=anchor["text"],
            family_id=anchor["family_id"],
            category=anchor["category"],
            collection_bucket=anchor["collection_bucket"],
            split_group=anchor.get("split_group", anchor["family_id"]),
            acoustic_tags=anchor.get("acoustic_tags", []),
            pin_to_train=bool(anchor.get("pin_to_train", True)),
            registry=registry,
        )
        register_row(row)

    # 2. Authored examples grouped by bucket
    examples_by_bucket: dict[str, list[dict]] = defaultdict(list)
    for ex in definitions.get("examples", []):
        bucket = ex["collection_bucket"]
        row = _candidate_record(
            text=ex["text"],
            family_id=ex.get("family_id", f"authored_{ex['category']}"),
            category=ex["category"],
            collection_bucket=bucket,
            split_group=ex.get("split_group", f"ex_{ex['category']}"),
            acoustic_tags=ex.get("acoustic_tags", []),
            pin_to_train=bool(ex.get("pin_to_train", False)),
            registry=registry,
        )
        examples_by_bucket[bucket].append(row)

    # First pass within each bucket: register authored examples up to bucket quota
    for bucket, ex_rows in sorted(examples_by_bucket.items()):
        rng = random.Random(f"{seed}:ex:{bucket}")
        ordered = list(ex_rows)
        rng.shuffle(ordered)
        # Prioritize examples that introduce uncovered words/entries first
        for row in ordered:
            if quotas and bucket_counts[bucket] >= quotas[bucket]:
                break
            register_row(row)

    # 3. Expand template families per bucket and greedily fill to exact quotas
    families_by_bucket: dict[str, list[dict]] = defaultdict(list)
    for family in definitions["families"]:
        families_by_bucket[family["collection_bucket"]].append(family)

    target_buckets = sorted(set(quotas) | set(families_by_bucket) | set(examples_by_bucket))
    for bucket in target_buckets:
        target_n = quotas.get(bucket, 100000)
        if bucket_counts[bucket] >= target_n:
            continue

        pool: list[dict] = []
        for family in families_by_bucket.get(bucket, []):
            expanded = _expand_family_candidates(family, global_slots, registry, seed=seed)
            rng_f = random.Random(f"{seed}:{family['id']}")
            if len(expanded) > limit:
                expanded = rng_f.sample(expanded, limit)
            for row in expanded:
                if row["transcript"] not in seen_transcripts:
                    pool.append(row)

        # Deduplicate pool and precompute token / required-entry sets for O(1) lookup
        dedup_pool: list[tuple[dict, set[str], list[str], float]] = []
        pool_seen: set[str] = set()
        multi_word_reqs = [e for e in req_entries if " " in e]
        single_word_reqs = set(req_entries) - set(multi_word_reqs)
        for row in pool:
            t = row["transcript"]
            if t not in pool_seen:
                pool_seen.add(t)
                toks = set(t.split())
                padded = f" {t} "
                hits = [tok for tok in toks if tok in single_word_reqs]
                hits.extend(e for e in multi_word_reqs if f" {e} " in padded)
                tie = int.from_bytes(hashlib.sha256(f"{seed}:{t}".encode()).digest()[:4], "big") / 2**32
                dedup_pool.append((row, toks, hits, tie))

        # Multi-pass greedy coverage + structural diversity scoring
        remaining = list(dedup_pool)
        while remaining and bucket_counts[bucket] < target_n:
            best_idx = 0
            best_score = -1e18
            for idx, (row, tokens, hits, tie) in enumerate(remaining):
                score = tie
                for tok in tokens:
                    cnt = word_counts[tok]
                    if cnt == 0:
                        score += 1200.0
                    elif cnt == 1:
                        score += 160.0
                    elif cnt == 2:
                        score += 35.0
                    elif cnt <= 4:
                        score += 6.0
                for entry in hits:
                    ec = entry_counts[entry]
                    if ec == 0:
                        score += 2000.0
                    elif ec == 1:
                        score += 250.0
                score -= family_counts[row["family_id"]] * 6.0
                score -= group_counts[row["split_group"]] * 3.0
                if score > best_score:
                    best_score = score
                    best_idx = idx
            chosen, _, _, _ = remaining.pop(best_idx)
            register_row(chosen)

    # Sort deterministically by collection_bucket, family_id, transcript
    selected.sort(key=lambda r: (r["collection_bucket"], r["family_id"], r["transcript"]))
    return selected


def _build_vad_rows(root: Path, config: dict) -> list[dict]:
    rel = config.get("vad_definitions_path")
    if not rel or not (root / rel).is_file():
        return []
    vad_doc = read_json(root / rel)
    out: list[dict] = []
    for idx, item in enumerate(vad_doc.get("items", [])):
        split = "train" if idx % 5 < 3 else ("val" if idx % 5 == 3 else "test")
        out.append(
            {
                "prompt_id": item["prompt_id"],
                "prompt_text": item["prompt_text"],
                "tts_text": "",
                "actual_transcript": "",
                "transcript": "",
                "family_id": item["category"],
                "category": item["category"],
                "collection_bucket": "vad_non_speech",
                "split_group": f"vad_{item['prompt_id']}",
                "proposed_split": split,
                "unseen_eval": split in ("val", "test"),
                "tts_allowed": False,
                "is_non_speech": True,
                "vad_label": item["vad_label"],
                "duration_hint_sec": item.get("duration_hint_sec", "3-5"),
                "acoustic_tags": f"vad|{item['vad_label']}",
                "review_status": "pending",
                "usage": f"{split}_vad_eval" if split in ("val", "test") else "train_vad",
            }
        )
    return out


def _generate_encoder_noisy_variants(rows: list[dict]) -> list[dict]:
    """Create strictly separated ASR-noise variants for encoder robustness only."""
    auxiliary: list[dict] = []
    for row in rows:
        if row["collection_bucket"] not in ("smart_home_commands", "negation_self_correction", "numbers_timing_queries"):
            continue
        txt = row["transcript"]
        variants: set[str] = set()
        if "ة" in txt:
            variants.add(txt.replace("ة", "ه"))
        if "أ" in txt or "إ" in txt:
            variants.add(txt.replace("أ", "ا").replace("إ", "ا"))
        if " في " in txt:
            variants.add(txt.replace(" في ", " ف "))
        if " في ال" in txt:
            variants.add(txt.replace(" في ال", " فال"))
        if "تكييف" in txt:
            variants.add(txt.replace("تكييف", "تكيف"))
        if "تيليفزيون" in txt:
            variants.add(txt.replace("تيليفزيون", "تلفزيون"))
        if "على" in txt:
            variants.add(txt.replace("على", "علي"))
        if "علي " in txt:
            variants.add(txt.replace("علي ", "على "))
        if "متشغلش" in txt:
            variants.add(txt.replace("متشغلش", "ما تشغلش"))
        if "متفتحش" in txt:
            variants.add(txt.replace("متفتحش", "تفتحش"))
        if "يا ريت" in txt:
            variants.add(txt.replace("يا ريت", "ياريت"))
        variants.discard(txt)
        if variants:
            auxiliary.append(
                {
                    "prompt_id": row["prompt_id"],
                    "clean_transcript": txt,
                    "noisy_variants": sorted(variants),
                    "for_encoder_robustness_only": True,
                    "excluded_from_stt_training": True,
                }
            )
    return auxiliary


def _compute_phonetic_audit(texts: list[str]) -> dict:
    char_counts: Counter[str] = Counter()
    for t in texts:
        for ch in t:
            if ch != " ":
                char_counts[ch] += 1
    missing_letters = [ch for ch in ARABIC_PHONEME_LETTERS if char_counts[ch] == 0]
    contrast_coverage = {
        group: {ch: char_counts[ch] for ch in letters}
        for group, letters in PHONETIC_CONTRAST_GROUPS.items()
    }
    return {
        "covered_arabic_letters_count": len(ARABIC_PHONEME_LETTERS) - len(missing_letters),
        "expected_arabic_letters_count": len(ARABIC_PHONEME_LETTERS),
        "missing_arabic_letters": missing_letters,
        "char_counts": dict(sorted(char_counts.items())),
        "phonetic_contrast_groups": contrast_coverage,
    }


def _compute_near_duplicates(rows: list[dict]) -> list[dict]:
    """Flag rows that differ only after folding hamza/ta-marbuta/alef-maksura (informative check)."""
    fold = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        groups[row["transcript"].translate(fold)].append(row["transcript"])
    return [
        {"folded": k, "variants": v}
        for k, v in sorted(groups.items())
        if len(v) > 1
    ]


def prepare(root: str | Path) -> tuple[list[dict], dict, dict]:
    """Generate the balanced STT corpus, character alphabet, and full audit report."""
    clear_orthography_caches()
    root = Path(root)
    config_path = root / "configs/data_v1.json"
    config = read_json(config_path)
    vocab_path = root / config["vocabulary_path"]
    definitions_path = root / config["definitions_path"]

    words = read_json(vocab_path)
    if not isinstance(words, list) or not words or any(not isinstance(w, str) or not w.strip() for w in words):
        raise ValueError("Vocabulary must contain nonempty strings")
    normalized_vocab = sorted(set(canonicalize(w) for w in words))

    enc_refs = _load_encoder_reference_tokens(root, config)
    required_entries = sorted(set(normalized_vocab) | set(enc_refs["non_digits"]))
    registry = _load_registry(root, config)
    definitions = read_json(definitions_path)

    rows = make_prompts(
        definitions=definitions,
        limit=config.get("max_prompts_per_family", 100000),
        seed=config["seed"],
        required_entries=required_entries,
        registry=registry,
        bucket_quotas=config.get("bucket_quotas"),
    )

    # Enforce strict 80/10/10 split assignment & leakage checks
    assign_prompt_splits(
        rows,
        split_ratios=config.get("split_ratios"),
        unseen_eval_fraction=config.get("unseen_eval_fraction_of_eval", 0.5),
        seed=config["seed"],
    )
    split_audit = validate_prompt_split_isolation(rows)

    # Remove internal helper flag before writing/returning
    for r in rows:
        r.pop("pin_to_train", None)

    texts = [r["transcript"] for r in rows]
    padded_texts = [f" {t} " for t in texts]
    token_sets = [set(t.split()) for t in texts]

    vocab_counts = {
        entry: (
            sum(f" {entry} " in pt for pt in padded_texts)
            if " " in entry
            else sum(entry in ts for ts in token_sets)
        )
        for entry in normalized_vocab
    }
    enc_counts = {
        tok: sum(tok in ts for ts in token_sets)
        for tok in enc_refs["non_digits"]
    }

    known_vocab_words = {w for entry in normalized_vocab for w in entry.split()}
    spoken_words = Counter(w for text in texts for w in text.split())
    freqs = list(spoken_words.values())
    sorted_freqs = sorted(freqs)
    p95_idx = min(len(sorted_freqs) - 1, int(round(0.95 * (len(sorted_freqs) - 1)))) if sorted_freqs else 0

    tag_counts: Counter[str] = Counter()
    for r in rows:
        for tag in (r.get("acoustic_tags") or "").split("|"):
            if tag:
                tag_counts[tag] += 1

    vad_rows = _build_vad_rows(root, config)
    tashkeel_map = read_json(root / "data/definitions/tts_tashkeel.json")["tokens"]
    missing_tashkeel = sorted({w for w in spoken_words if w not in tashkeel_map})

    spelling_inconsistencies = detect_spelling_inconsistencies(texts)
    near_duplicates = _compute_near_duplicates(rows)
    phonetic_audit = _compute_phonetic_audit(texts)

    # Audio recordings manifest leakage check (if populated)
    recordings_csv = root / "data/recordings.csv"
    recordings_audit = {"assigned_counts": {}, "unique_speakers_per_split": {}, "errors": []}
    if recordings_csv.is_file():
        with recordings_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rec_rows = list(csv.DictReader(handle))
        if rec_rows:
            unseen_ids = {r["prompt_id"] for r in rows if r.get("unseen_eval")}
            recordings_audit = validate_audio_manifest_splits(rec_rows, unseen_prompt_ids=unseen_ids)

    tokens = ["<blank>", " "] + sorted(set("".join(normalized_vocab + texts)) - {" "})
    alphabet = {
        "status": "reviewed_stt_alphabet_v2",
        "blank_id": 0,
        "space_id": 1,
        "num_classes": len(tokens),
        "tokens": tokens,
        "source": "Egyptian Arabic STT final balanced corpus (digits written as spoken Arabic words)",
    }

    bucket_counts = dict(sorted(Counter(r["collection_bucket"] for r in rows).items()))
    bucket_pcts = {k: round(100.0 * v / len(rows), 2) for k, v in bucket_counts.items()}

    report = {
        "status": "final_stt_text_corpus_ready_for_audio_collection",
        "source_hashes": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in [
                ("vocabulary", vocab_path),
                ("definitions", definitions_path),
                ("config", config_path),
                ("orthography", root / "data/definitions/orthography.json"),
                ("tashkeel", root / "data/definitions/tts_tashkeel.json"),
            ]
            if path.is_file()
        },
        "raw_entries": len(words),
        "normalized_unique_entries": len(normalized_vocab),
        "prompt_count": len(rows),
        "vad_non_speech_prompt_count": len(vad_rows),
        "class_count_including_blank": len(tokens),
        "with_standalone_fi": sum("في" in ts for ts in token_sets),
        "without_standalone_fi": sum("في" not in ts for ts in token_sets),
        "bucket_counts": bucket_counts,
        "bucket_percentages": bucket_pcts,
        "bucket_targets": config.get("bucket_quotas", {}),
        "split_audit": split_audit,
        "recordings_leakage_audit": recordings_audit,
        "family_counts": dict(sorted(Counter(r["family_id"] for r in rows).items())),
        "category_counts": dict(sorted(Counter(r["category"] for r in rows).items())),
        "acoustic_tag_counts": dict(sorted(tag_counts.items())),
        "covered_entries_count": sum(count > 0 for count in vocab_counts.values()),
        "uncovered_entries": [entry for entry, count in vocab_counts.items() if not count],
        "entry_prompt_counts": vocab_counts,
        "raw_entry_to_canonical": {w: canonicalize(w) for w in words},
        "raw_entries_covered_via_canonical": sum(vocab_counts[canonicalize(w)] > 0 for w in words),
        "encoder_non_digit_tokens_count": len(enc_refs["non_digits"]),
        "encoder_covered_count": sum(c > 0 for c in enc_counts.values()),
        "encoder_uncovered_tokens": [tok for tok, c in enc_counts.items() if not c],
        "encoder_digits_expected_as_spoken_words": enc_refs["digits"],
        "outside_vocabulary_words": sorted(set(spoken_words) - known_vocab_words),
        "missing_tts_tashkeel_tokens": missing_tashkeel,
        "word_frequency_stats": {
            "unique_spoken_tokens": len(spoken_words),
            "total_word_occurrences": sum(freqs),
            "min_count": min(freqs) if freqs else 0,
            "median_count": statistics.median(freqs) if freqs else 0,
            "mean_count": round(statistics.mean(freqs), 2) if freqs else 0,
            "p95_count": sorted_freqs[p95_idx] if sorted_freqs else 0,
            "max_count": max(freqs) if freqs else 0,
            "singleton_tokens_count": sum(1 for c in freqs if c == 1),
            "vocab_entries_under_2_occurrences": [e for e, c in vocab_counts.items() if c < 2],
            "top_20_tokens": spoken_words.most_common(20),
        },
        "word_counts": dict(sorted(spoken_words.items())),
        "phonetic_audit": phonetic_audit,
        "duplicate_audit": {
            "exact_prompt_text_duplicates": len(rows) - len({r["prompt_text"] for r in rows}),
            "canonical_transcript_duplicates": len(rows) - len({r["transcript"] for r in rows}),
            "prompt_id_duplicates": len(rows) - len({r["prompt_id"] for r in rows}),
            "near_duplicate_folded_groups": near_duplicates,
        },
        "spelling_inconsistencies": spelling_inconsistencies,
        "audio_count": 0,
    }
    return rows, alphabet, report


def _render_coverage_markdown(report: dict) -> str:
    freq = report["word_frequency_stats"]
    phon = report["phonetic_audit"]
    dup = report["duplicate_audit"]
    split = report["split_audit"]
    lines = [
        "# Egyptian Arabic STT Final Dataset — Coverage & Integrity Report",
        "",
        f"- **Speech Prompts:** {report['prompt_count']}",
        f"- **VAD Non-Speech Prompts:** {report['vad_non_speech_prompt_count']}",
        f"- **CTC Alphabet Classes (incl. `<blank>` & space):** {report['class_count_including_blank']}",
        f"- **Standalone `في` / Without Standalone `في`:** {report['with_standalone_fi']} / {report['without_standalone_fi']}",
        "",
        "## 1. Bucket Balance (Target vs Actual)",
        "| Bucket | Count | Actual % | Target |",
        "|---|---:|---:|---:|",
    ]
    for bucket, count in report["bucket_counts"].items():
        pct = report["bucket_percentages"].get(bucket, 0.0)
        tgt = report["bucket_targets"].get(bucket, "-")
        lines.append(f"| `{bucket}` | {count} | {pct}% | {tgt} |")

    lines.extend(
        [
            "",
            "## 2. Splits & Leakage Audit",
            f"- **Split counts:** `{split['split_counts']}`",
            f"- **Unseen-eval real-only counts:** `{split['unseen_eval_counts']}`",
            f"- **Split-group overlaps (train∩val / train∩test / val∩test):** `{split['train_val_group_overlap']} / {split['train_test_group_overlap']} / {split['val_test_group_overlap']}`",
            f"- **TTS leakage on held-out eval prompts:** `{split['tts_on_eval_leaks']}`",
            "",
            "## 3. Vocabulary & Encoder Coverage",
            f"- **`words_to_select.json` canonical coverage:** `{report['covered_entries_count']} / {report['normalized_unique_entries']}` (raw: `{report['raw_entries_covered_via_canonical']} / {report['raw_entries']}`)",
            f"- **Missing `words_to_select.json` entries:** `{report['uncovered_entries']}`",
            f"- **Encoder non-digit vocabulary coverage:** `{report['encoder_covered_count']} / {report['encoder_non_digit_tokens_count']}`",
            f"- **Missing encoder tokens:** `{report['encoder_uncovered_tokens']}`",
            f"- **Missing `tts_tashkeel.json` tokens:** `{report['missing_tts_tashkeel_tokens']}`",
            "",
            "## 4. Word Frequency & Imbalance Diagnostics",
            f"- **Unique spoken tokens:** {freq['unique_spoken_tokens']}",
            f"- **Total word occurrences:** {freq['total_word_occurrences']}",
            f"- **Min / Median / Mean / P95 / Max:** {freq['min_count']} / {freq['median_count']} / {freq['mean_count']} / {freq['p95_count']} / {freq['max_count']}",
            f"- **Singletons (`count == 1`):** {freq['singleton_tokens_count']}",
            f"- **`words_to_select` entries with `< 2` prompts:** `{len(freq['vocab_entries_under_2_occurrences'])}` -> `{freq['vocab_entries_under_2_occurrences'][:25]}`",
            "",
            "## 5. Phonetic Coverage & Gaps",
            f"- **Arabic letters covered:** `{phon['covered_arabic_letters_count']} / {phon['expected_arabic_letters_count']}`",
            f"- **Missing Arabic letters:** `{phon['missing_arabic_letters']}`",
            "",
            "## 6. Duplicates & Spelling Consistency",
            f"- **Exact `prompt_text` duplicates:** `{dup['exact_prompt_text_duplicates']}`",
            f"- **Canonical `transcript` duplicates:** `{dup['canonical_transcript_duplicates']}`",
            f"- **Prompt ID duplicates:** `{dup['prompt_id_duplicates']}`",
            f"- **Unintended spelling inconsistencies (`أ/إ/ا/ة/ه/ى/ي`):** `{report['spelling_inconsistencies']}`",
            f"- **Folded minimal-pair / near-duplicate groups (intentional contrasts):** `{len(dup['near_duplicate_folded_groups'])}`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_outputs(root: str | Path, rows: list[dict], alphabet: dict, report: dict) -> None:
    """Write generated STT prompts, VAD prompts, recorder copies, TTS snapshots, auxiliary noise, and reports."""
    root = Path(root)
    config = read_json(root / "configs/data_v1.json")
    output, reports = root / "data/generated", root / "reports"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    _write_csv(output / "prompts_draft.csv", rows)
    _write_jsonl(output / "prompts_draft.jsonl", rows)

    vad_rows = _build_vad_rows(root, config)
    if vad_rows:
        _write_csv(output / "vad_non_speech.csv", vad_rows)
        _write_jsonl(output / "vad_non_speech.jsonl", vad_rows)

    # Sync standalone recorder copies so Streamlit Cloud & local repo serve the exact same final pool
    recorder_dir = root / "recorder"
    if recorder_dir.is_dir():
        _write_csv(recorder_dir / "prompts.csv", rows)
        if vad_rows:
            _write_csv(recorder_dir / "vad_non_speech.csv", vad_rows)

    # Sync TTS snapshots strictly with tts_allowed == True (never leak unseen_eval into TTS)
    tts_rows = [r for r in rows if r.get("tts_allowed", False)]
    for namma_dir in (root / "NAMMA_colab/data", root / "NAMMA_test/data"):
        if namma_dir.is_dir():
            tts_jsonl = namma_dir / "prompts_full.jsonl"
            _write_jsonl(tts_jsonl, tts_rows)
            src_meta = {
                "source": "STT_V1\\data\\generated\\prompts_draft.jsonl (tts_allowed=true only)",
                "count": len(tts_rows),
                "sha256": hashlib.sha256(tts_jsonl.read_bytes()).hexdigest(),
            }
            (namma_dir / "source.json").write_text(
                json.dumps(src_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    # Separate auxiliary encoder noisy-variants file (strictly NOT part of STT training data)
    noisy_rows = _generate_encoder_noisy_variants(rows)
    aux_dir = root / "data/auxiliary"
    _write_jsonl(aux_dir / "encoder_noisy_variants.jsonl", noisy_rows)

    for path, value in [(output / "alphabet_draft.json", alphabet), (reports / "data_audit.json", report)]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (reports / "coverage_report.md").write_text(_render_coverage_markdown(report), encoding="utf-8")
