from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.training import train_one


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=("base", "smoke"), default="base")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / f"{args.config}.yaml").read_text(encoding="utf-8"))
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    for seed in seeds:
        print(train_one(ROOT, cfg, "encoder", seed))
