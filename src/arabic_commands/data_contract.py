"""Shared data-generation semantics; no model or training dependencies."""
from __future__ import annotations

import hashlib
import re

from .normalization import normalize

DATA_VERSION = "encoder-v1.2-data2"
RESERVED_TRAIN_PAIRS = {("FAN", "BEDROOM"), ("AC", "LIVING_ROOM"), ("TV", "ROOM1")}
SETTABLE_DEVICES = ("LIGHT", "FAN", "AC", "TV")
NUMBER_WORDS = {
    0: ["صفر"], 1: ["واحد", "واحدة"], 2: ["اتنين", "اثنين"],
    3: ["تلاتة", "ثلاثة"], 4: ["اربعة"], 5: ["خمسة"], 6: ["ستة"],
    7: ["سبعة"], 8: ["تمانية", "ثمانية"], 9: ["تسعة"], 10: ["عشرة"],
    11: ["حداشر", "احد عشر"], 15: ["خمستاشر", "خمسة عشر"],
    16: ["ستاشر", "ستة عشر"], 17: ["سبعتاشر", "سبعة عشر"],
    18: ["تمنتاشر", "ثمانية عشر"], 19: ["تسعتاشر", "تسعة عشر"],
    20: ["عشرين"], 21: ["واحد وعشرين"], 22: ["اتنين وعشرين", "اثنين وعشرين"],
    23: ["تلاتة وعشرين", "ثلاثة وعشرين"], 24: ["اربعة وعشرين"],
    25: ["خمسة وعشرين"], 26: ["ستة وعشرين"], 27: ["سبعة وعشرين"],
    28: ["تمانية وعشرين", "ثمانية وعشرين"], 29: ["تسعة وعشرين"],
    30: ["تلاتين", "ثلاثين"], 31: ["واحد وتلاتين"], 50: ["خمسين"],
    99: ["تسعة وتسعين"],
}


def number_surface(value: int, rng, style: str | None = None) -> str:
    style = style or rng.choice(("digits", "digits", "arabic_digits", "words"))
    if style == "words" and value in NUMBER_WORDS:
        return rng.choice(NUMBER_WORDS[value])
    if style == "arabic_digits":
        return str(value).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    return str(value)


def structural_key(pattern: str) -> str:
    """Collapse optional slots and equivalent location/politeness expansions.

    Family IDs remain descriptive; this key owns split allocation. Apply before
    expansion so optional empty strings cannot leak siblings into another split.
    """
    text = pattern.replace("{polite}", "").replace("{level_word}", "")
    for phrase in ("من فضلك", "لو سمحت", "بعد اذنك", "لو تكرمت"):
        text = text.replace(phrase, "")
    for phrase in ("الموجود{feminine_suffix} في", "الموجودة في", "الموجود في", "اللي في", "بتاعة", "بتاع"):
        text = text.replace(phrase + " {room}", "{connector} {room}")
    text = text.replace("في {room}", "{connector} {room}")
    return normalize(" ".join(text.split()))


def structural_id(kind: str, pattern: str) -> str:
    # Actions intentionally do not participate: ON and OFF siblings stay together.
    return hashlib.sha256(f"{kind}|{structural_key(pattern)}".encode()).hexdigest()[:16]
