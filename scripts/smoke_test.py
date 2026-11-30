"""Small end-to-end run; execute only after installing and running pytest."""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.generate_data import generate
from arabic_commands.validate_data import validate_generated, validate_challenge
from arabic_commands.datasets import read_jsonl
from arabic_commands.tokenizer import train
from arabic_commands.training import train_one
from arabic_commands.evaluation import evaluate_checkpoint


if __name__ == "__main__":
    cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    generate(ROOT, cfg)
    validate_generated(ROOT, cfg)
    validate_challenge(ROOT)
    rows = read_jsonl(ROOT / "data/generated/train.jsonl")
    train([r["text"] for r in rows], cfg["tokenizer_vocab_size"], ROOT / "artifacts/tokenizer.json")
    test = read_jsonl(ROOT / "data/generated/test.jsonl")
    for kind in ("encoder", "decoder"):
        run = train_one(ROOT, cfg, kind, cfg["seeds"][0])
        result = evaluate_checkpoint(ROOT, run / "best.pt", test)
        print(kind, run, result["raw"]["metrics"])
