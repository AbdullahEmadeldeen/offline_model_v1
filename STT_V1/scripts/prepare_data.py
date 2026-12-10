"""Optional CLI; notebook 01 uses the same functions."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_preparation import prepare, write_outputs
if __name__ == "__main__":
    rows, alphabet, report = prepare(ROOT)
    write_outputs(ROOT, rows, alphabet, report)
    for key in ["prompt_count", "with_standalone_fi", "without_standalone_fi", "covered_entries_count", "normalized_unique_entries", "class_count_including_blank"]:
        print(f"{key}: {report[key]}")
    print("Draft text only. No audio generated.")
