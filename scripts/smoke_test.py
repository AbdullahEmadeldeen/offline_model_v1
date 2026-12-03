"""Small end-to-end run; execute only after installing and running pytest."""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.generate_data import generate
from arabic_commands.validate_data import validate_generated, validate_challenge
from arabic_commands.datasets import read_jsonl
from arabic_commands.tokenizer import prepare_tokenizer
from arabic_commands.training import train_one
from arabic_commands.evaluation import evaluate_checkpoint


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare and validate smoke data; model training is opt-in")
    parser.add_argument("--train-model", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    generate(ROOT, cfg)
    validate_generated(ROOT, cfg)
    validate_challenge(ROOT)
    print(prepare_tokenizer(ROOT, cfg))
    if not args.train_model:
        print("Data checks complete; no model training requested")
        raise SystemExit(0)
    test = read_jsonl(ROOT / "data/generated/test.jsonl")
    for kind in ("encoder",):
        run = train_one(ROOT, cfg, kind, cfg["seeds"][0])
        result = evaluate_checkpoint(ROOT, run / "best.pt", test)
        print(kind, run, result["raw"]["metrics"])
