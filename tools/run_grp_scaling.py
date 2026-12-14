#!/usr/bin/env python3
"""Run GRP stage-2 experiment 1 over nested training-set sizes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mahjong_ai.grp.config import load_experiment_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--sizes", default="1000,5000,10000,50000,100000")
    parser.add_argument("--prefix", default="grp-phase2-scaling")
    parser.add_argument("--reuse-complete", action="store_true")
    parser.add_argument("--resume-incomplete", action="store_true")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",")]
    results = []
    for size in sizes:
        config = load_experiment_config(
            args.config,
            overrides=[
                f"experiment_id={json.dumps(f'{args.prefix}-{size}')}",
                f"purpose={json.dumps(f'Experiment 1: training data scaling ({size} matches)')}",
                f"training.max_train_matches={size}",
            ],
        )
        run_dir = Path(config.output_root) / config.experiment_id
        result_path = run_dir / "result.json"
        if not (args.reuse_complete and result_path.exists()):
            command = [
                sys.executable,
                "tools/run_grp_experiment.py",
                args.config,
                "--set",
                f"experiment_id={json.dumps(config.experiment_id)}",
                "--set",
                f"purpose={json.dumps(config.purpose)}",
                "--set",
                f"training.max_train_matches={size}",
            ]
            if args.resume_incomplete and (run_dir / "checkpoint-last.pt").exists():
                command.append("--resume")
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        results.append(json.loads(result_path.read_text(encoding="utf-8")))
    rows = [_row(size, result) for size, result in zip(sizes, results, strict=True)]
    baseline = rows[0]
    for row in rows:
        row["cross_entropy_improvement_vs_1000"] = baseline["cross_entropy"] - row["cross_entropy"]
        row["brier_improvement_vs_1000"] = baseline["brier_score"] - row["brier_score"]
    root = Path(results[0]["config"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{args.prefix}-summary.json").write_text(
        json.dumps({"experiment": "training_data_scaling", "models": rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / f"{args.prefix}-summary.md").write_text(_markdown(args.prefix, rows), encoding="utf-8")
    print(json.dumps(rows, indent=2))


def _row(size: int, result: dict) -> dict:
    metrics = result["validation"]
    training = result["training"]
    return {
        "train_matches_requested": size,
        "experiment_id": result["experiment_id"],
        "train_rows": result["data"]["load_stats"]["train"]["rows"],
        "cross_entropy": metrics["cross_entropy"],
        "brier_score": metrics["brier_score"],
        "accuracy": metrics["accuracy"],
        "calibration_ece": metrics["calibration"]["ece"],
        "rank_point_rmse": metrics["rank_point_rmse"],
        "best_epoch": training["best_epoch"],
        "optimizer_steps": training["optimizer_steps"],
        "training_seconds": training["training_seconds"],
        "inference_seconds": metrics["inference_seconds"],
        "model_only_batched_seconds": metrics["model_only_batched_seconds"],
        "peak_process_memory_bytes": training["peak_process_memory_bytes"],
        "bootstrap": metrics.get("bootstrap"),
    }


def _markdown(prefix: str, rows: list[dict]) -> str:
    lines = [
        f"# {prefix}",
        "",
        "Final test was not evaluated.",
        "",
        "| Train matches | Rows | CE | Brier | Accuracy | ECE | Point RMSE | Best epoch | Steps | Train s | Peak RSS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['train_matches_requested']} | {row['train_rows']} | {row['cross_entropy']:.6f} | "
            f"{row['brier_score']:.6f} | {row['accuracy']:.6f} | {row['calibration_ece']:.6f} | "
            f"{row['rank_point_rmse']:.4f} | {row['best_epoch']} | {row['optimizer_steps']} | "
            f"{row['training_seconds']:.2f} | {row['peak_process_memory_bytes']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
