from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.inference import predict
from arabic_commands.schema import json_record


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("text")
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    record, details = predict(ROOT, args.checkpoint, args.text, args.threshold)
    print(json_record(record) if record else "null")
    print(json.dumps(details, ensure_ascii=False), file=sys.stderr)
