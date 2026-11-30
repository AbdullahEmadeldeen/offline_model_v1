from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.generate_data import generate
from arabic_commands.validate_data import validate_generated, validate_challenge


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("base", "smoke"), default="base")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / f"{args.config}.yaml").read_text(encoding="utf-8"))
    manifest = generate(ROOT, cfg)
    validate_generated(ROOT, cfg)
    validate_challenge(ROOT)
    print(manifest)
