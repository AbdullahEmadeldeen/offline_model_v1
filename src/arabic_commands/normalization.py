"""Loss-conservative Arabic text normalization."""
from __future__ import annotations

import re
import unicodedata

VERSION = "arabic-light-v1"
CONFIG = {"version": VERSION, "unicode_form": "NFKC", "remove_diacritics": True,
          "remove_tatweel": True, "fold_alef": True, "fold_alef_maksura": False,
          "fold_ta_marbuta": False, "digits": "western", "punctuation": "spaces"}
_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT = re.compile(r"[^\w\s<>]", re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text).replace("ـ", "")
    text = text.translate(_DIGITS).translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا"}))
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()
