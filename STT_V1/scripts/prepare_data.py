"""Optional CLI; notebook 01 uses the same functions."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_preparation import prepare, write_outputs

if __name__ == "__main__":
    rows, alphabet, report = prepare(ROOT)
    write_outputs(ROOT, rows, alphabet, report)
    for key in [
        "prompt_count",
        "vad_non_speech_prompt_count",
        "with_standalone_fi",
        "without_standalone_fi",
        "covered_entries_count",
        "normalized_unique_entries",
        "encoder_covered_count",
        "encoder_non_digit_tokens_count",
        "class_count_including_blank",
    ]:
        print(f"{key}: {report[key]}")
    print("buckets:", report["bucket_counts"])
    print("splits:", report["split_audit"]["split_counts"])
    print("uncovered_entries:", report["uncovered_entries"])
    print("encoder_uncovered:", report["encoder_uncovered_tokens"])
    print("missing_tashkeel:", report["missing_tts_tashkeel_tokens"])
    print("spelling_inconsistencies:", report["spelling_inconsistencies"])
    print("Final STT prompt corpus & coverage report generated. No audio generated.")
