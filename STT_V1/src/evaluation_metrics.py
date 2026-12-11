"""Architecture-independent STT evaluation metrics (CER, WER, Negation, Number, Critical Words, VAD)."""
from __future__ import annotations

from typing import Iterable, Mapping

from orthography import canonicalize

NEGATION_WORDS = frozenset(
    {
        "لا",
        "لأ",
        "مش",
        "بلاش",
        "اوعى",
        "مفيش",
        "متشغلش",
        "متطفيش",
        "متقفلش",
        "متفتحش",
        "متولعش",
        "متعليش",
        "متوطيش",
        "متوقفش",
        "متخليش",
        "تشغلش",
        "تطفيش",
        "تقفلش",
        "تفتحش",
        "مخدتش",
        "لسه",
    }
)

NUMBER_WORDS = frozenset(
    {
        "صفر",
        "واحد",
        "واحدة",
        "اتنين",
        "اثنين",
        "تلاتة",
        "ثلاثة",
        "أربعة",
        "خمس",
        "خمسة",
        "ستة",
        "سبعة",
        "تمانية",
        "ثمانية",
        "تسعة",
        "عشر",
        "عشرة",
        "حداشر",
        "احد",
        "خمستاشر",
        "ستاشر",
        "سبعتاشر",
        "تمنتاشر",
        "تسعتاشر",
        "عشرين",
        "تلاتين",
        "ثلاثين",
        "وأربعين",
        "واربعين",
        "خمسين",
        "وتسعين",
        "نص",
        "ونص",
        "ربع",
        "تلت",
        "درجة",
        "درجات",
        "درجتين",
        "سالب",
        "النص",
    }
)

CRITICAL_WORDS = frozenset(
    {
        "شغل",
        "افتح",
        "ولع",
        "فعل",
        "اطفي",
        "طفي",
        "اقفل",
        "قفل",
        "وقف",
        "خلي",
        "اضبط",
        "اظبط",
        "ظبط",
        "علي",
        "زود",
        "ارفع",
        "قوي",
        "وطي",
        "قلل",
        "نزل",
        "خفف",
        "هدي",
        "نور",
        "النور",
        "لمبة",
        "اللمبة",
        "إضاءة",
        "الإضاءة",
        "مروحة",
        "المروحة",
        "تكييف",
        "التكييف",
        "مكيف",
        "المكيف",
        "تلفزيون",
        "التلفزيون",
        "شاشة",
        "الشاشة",
        "جرس",
        "الجرس",
        "الصالة",
        "المطبخ",
        "الحمام",
        "النوم",
        "الأطفال",
        "أيوة",
        "اه",
        "نعم",
        "تمام",
        "ماشي",
        "حاضر",
        "الغي",
        "إلغاء",
        "استنى",
        "ساعدني",
        "إلحقني",
        "النجدة",
        "الدوا",
        "غاز",
        "دخان",
        "حريقة",
        *NEGATION_WORDS,
        *NUMBER_WORDS,
    }
)


def levenshtein(seq_a: list | str, seq_b: list | str) -> int:
    """Exact Wagner-Fischer edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _extract_tokens(text: str, vocab: frozenset[str]) -> list[str]:
    return [tok for tok in canonicalize(text).split() if tok in vocab]


def evaluate_stt_predictions(records: Iterable[Mapping]) -> dict:
    """Compute STT-only recognition metrics from reference/hypothesis pairs.

    Each item expects:
      - reference (str): canonical ground-truth transcript ("" for non-speech)
      - prediction (str): raw or normalized STT hypothesis
      - is_non_speech (bool, optional): True for silence/noise/non-speech VAD items
    """
    rows = list(records)
    speech_rows = [r for r in rows if not r.get("is_non_speech", False)]
    nonspeech_rows = [r for r in rows if r.get("is_non_speech", False)]

    char_edits = 0
    char_total = 0
    word_edits = 0
    word_total = 0
    sentence_exact = 0

    neg_utterances = 0
    neg_errors = 0

    num_utterances = 0
    num_exact = 0

    crit_edits = 0
    crit_total = 0

    for row in speech_rows:
        ref = canonicalize(str(row.get("reference", "")))
        hyp = canonicalize(str(row.get("prediction", "")))

        char_edits += levenshtein(ref, hyp)
        char_total += max(len(ref), 1) if ref else 0

        ref_words = ref.split()
        hyp_words = hyp.split()
        word_edits += levenshtein(ref_words, hyp_words)
        word_total += len(ref_words)

        if ref == hyp:
            sentence_exact += 1

        ref_negs = _extract_tokens(ref, NEGATION_WORDS)
        hyp_negs = _extract_tokens(hyp, NEGATION_WORDS)
        if ref_negs or hyp_negs:
            neg_utterances += 1
            if ref_negs != hyp_negs:
                neg_errors += 1

        ref_nums = _extract_tokens(ref, NUMBER_WORDS)
        if ref_nums:
            num_utterances += 1
            hyp_nums = _extract_tokens(hyp, NUMBER_WORDS)
            if ref_nums == hyp_nums:
                num_exact += 1

        ref_crit = _extract_tokens(ref, CRITICAL_WORDS)
        hyp_crit = _extract_tokens(hyp, CRITICAL_WORDS)
        if ref_crit:
            crit_edits += levenshtein(ref_crit, hyp_crit)
            crit_total += len(ref_crit)

    hallucinations = sum(1 for r in nonspeech_rows if canonicalize(str(r.get("prediction", ""))) != "")

    return {
        "speech_count": len(speech_rows),
        "non_speech_count": len(nonspeech_rows),
        "cer": (char_edits / char_total) if char_total else 0.0,
        "wer": (word_edits / word_total) if word_total else 0.0,
        "sentence_accuracy": (sentence_exact / len(speech_rows)) if speech_rows else 0.0,
        "negation_error_rate": (neg_errors / neg_utterances) if neg_utterances else 0.0,
        "negation_evaluated_count": neg_utterances,
        "number_accuracy": (num_exact / num_utterances) if num_utterances else 0.0,
        "number_evaluated_count": num_utterances,
        "critical_word_accuracy": max(0.0, 1.0 - (crit_edits / crit_total)) if crit_total else 0.0,
        "critical_word_count": crit_total,
        "vad_hallucination_rate": (hallucinations / len(nonspeech_rows)) if nonspeech_rows else 0.0,
    }
