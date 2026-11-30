from pathlib import Path
import json
import sys
import statistics
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arabic_commands.datasets import read_jsonl
from arabic_commands.evaluation import evaluate_checkpoint, fit_threshold, benchmark, teacher_forced_token_accuracy
from arabic_commands.inference import load_run


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--set", choices=("test", "dev_challenge", "final_challenge"), default="test")
    p.add_argument("--fit-gate", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    path = ROOT / (f"data/generated/{args.set}.jsonl" if args.set == "test" else f"data/challenge/{args.set}.jsonl")
    rows = read_jsonl(path)
    cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    summaries = []
    for checkpoint in args.checkpoints:
        threshold, reason = fit_threshold(ROOT, checkpoint, cfg["threshold_target_false_execution"]) if args.fit_gate else (None, "No gate requested")
        result = evaluate_checkpoint(ROOT, checkpoint, rows, threshold)
        model, _, state = load_run(ROOT, checkpoint)
        if result["ids"] != [row["id"] for row in rows]:
            raise ValueError("Evaluation ID mismatch")
        metadata = {"kind": state["kind"], "seed": state["seed"],
                    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "int8_weight_bytes_estimate": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        if state["kind"] == "decoder":
            metadata["teacher_forced_token_accuracy"] = teacher_forced_token_accuracy(ROOT, checkpoint, rows)
        if args.benchmark:
            metadata["benchmark"] = benchmark(ROOT, checkpoint, "شغل نور المطبخ")
        destination = ROOT / "reports" / checkpoint.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"{args.set}.json").write_text(json.dumps({"threshold": threshold, "gate_note": reason, "metadata": metadata, **result}, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append({"run": checkpoint.parent.name, "metadata": metadata, "metrics": result["post_validation"]["metrics"]})
        print(destination / f"{args.set}.json")
    aggregate = {}
    for kind in {item["metadata"]["kind"] for item in summaries}:
        group = [item for item in summaries if item["metadata"]["kind"] == kind]
        aggregate[kind] = {}
        for metric in group[0]["metrics"]:
            values = [item["metrics"][metric]["rate"] for item in group if item["metrics"][metric]["rate"] is not None]
            if values:
                aggregate[kind][metric] = {"seeds": len(values), "mean": statistics.mean(values),
                                            "spread_sd": statistics.stdev(values) if len(values) > 1 else None}
    summary_path = ROOT / "reports" / f"summary-{args.set}.json"
    summary_path.write_text(json.dumps({"runs": summaries, "aggregate": aggregate}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary_path)
