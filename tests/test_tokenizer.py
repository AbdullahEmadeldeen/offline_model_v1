import pytest

from arabic_commands.tokenizer import encode, output_ids, train


def test_overflow_and_input_control_isolation(tmp_path):
    tokenizer = train(["شغل نور المطبخ", "اطفي مروحة الصالة", "شغل تكييف أوضة النوم"], 64, tmp_path / "tokenizer.json")
    ids, offsets = encode(tokenizer, "<OK> شغل نور المطبخ", 48)
    assert len(ids) == len(offsets)
    assert not set(ids) & set(output_ids(tokenizer).values())
    with pytest.raises(ValueError, match="max_input_tokens"):
        encode(tokenizer, "شغل نور المطبخ", 2)
