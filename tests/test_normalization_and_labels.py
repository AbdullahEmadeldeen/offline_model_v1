from pathlib import Path

from arabic_commands.normalization import normalize
from arabic_commands.generate_data import families, assign_families
from arabic_commands.schema import ACTIONS, NEGATIVE_REASONS

ROOT = Path(__file__).resolve().parents[1]


def test_normalization_preserves_meaningful_distinctions():
    assert normalize("إضاءةُ  المَطْبَخ ـ ٢٤؟") == "اضاءة المطبخ 24"
    assert normalize("على") != normalize("علي")
    assert normalize("متشغلش") == "متشغلش"
    assert normalize("لمبة") != normalize("لمبه")
    assert normalize("اوضة ١") == "اوضة 1"


def test_negative_family_coverage_and_split_isolation():
    groups = assign_families(families(ROOT), 2026)
    ids = [f["id"] for group in groups.values() for f in group]
    assert len(ids) == len(set(ids))
    assert sum(f["kind"] == "OK" for group in groups.values() for f in group) >= 60
    for group in groups.values():
        for action in ACTIONS:
            assert sum(f["kind"] == "OK" and f["action"] == action for f in group) >= 3
        for reason in NEGATIVE_REASONS:
            assert sum(f["kind"] == reason for f in group) >= 3
