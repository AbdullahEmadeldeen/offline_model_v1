from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.datasets import read_jsonl
from arabic_commands.tokenizer import train, encode


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("base", "smoke"), default="base")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / f"{args.config}.yaml").read_text(encoding="utf-8"))
    rows = read_jsonl(ROOT / "data/generated/train.jsonl")
    tokenizer = train([r["text"] for r in rows], cfg["tokenizer_vocab_size"], ROOT / "artifacts/tokenizer.json")
    lengths = sorted(len(encode(tokenizer, r["text"], cfg["max_input_tokens"])[0]) for r in rows)
    unknown = tokenizer.token_to_id("[UNK]")
    tokens = [token for r in rows for token in encode(tokenizer, r["text"], cfg["max_input_tokens"])[0]]
    print({"achieved_vocab": tokenizer.get_vocab_size(), "length_p50": lengths[len(lengths)//2],
           "length_p95": lengths[int(.95*(len(lengths)-1))], "unknown_frequency": tokens.count(unknown)/len(tokens)})
