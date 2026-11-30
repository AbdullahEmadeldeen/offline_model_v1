from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.export import export_run


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    args = p.parse_args()
    for checkpoint in args.checkpoints:
        print(export_run(ROOT, checkpoint, ["شغل نور المطبخ", "ممكن تطفي المروحة في أوضة الأطفال", "شغل نور المكتب"]))
