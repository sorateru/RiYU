#!/usr/bin/env python3
"""Run the common A-D GRP feature ablation and aggregate its results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mahjong_ai.grp.config import load_experiment_config
from mahjong_ai.grp.experiment import run_experiment


MODELS = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--prefix", default="grp-preliminary")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON_VALUE")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    results = []
    for name, (differences, rank) in MODELS.items():
        overrides = [
            *args.set,
            f"experiment_id={json.dumps(f'{args.prefix}-{name.lower()}')}",
            f"features.score_differences={json.dumps(differences)}",
            f"features.current_rank={json.dumps(rank)}",
        ]
        config = load_experiment_config(args.config, overrides=overrides)
        results.append(run_experiment(config, resume=args.resume))
    output_root = Path(results[0]["config"]["output_root"])
    summary_json = output_root / f"{args.prefix}-summary.json"
    summary_md = output_root / f"{args.prefix}-summary.md"
    rows = [_summary_row(name, result) for name, result in zip(MODELS, results, strict=True)]
    summary_json.write_text(
        json.dumps({"prefix": args.prefix, "models": rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary_md.write_text(_markdown(args.prefix, rows), encoding="utf-8")
    print(json.dumps(rows, indent=2))


def _summary_row(name: str, result: dict) -> dict:
    test = result["test"] or result["validation"]
    training = result["training"]
    return {
        "model": name,
        "experiment_id": result["experiment_id"],
        "input_dim": result["data"]["input_dim"],
        "cross_entropy": test["cross_entropy"],
        "brier_score": test["brier_score"],
        "calibration_ece": test["calibration"]["ece"],
        "accuracy": test["accuracy"],
        "rank_point_rmse": test["rank_point_rmse"],
        "rank_point_mae": test["rank_point_mae"],
        "training_seconds": training["training_seconds"],
        "inference_seconds": test["inference_seconds"],
        "parameters": training["parameter_count"],
        "peak_memory_bytes": training["peak_process_memory_bytes"],
        "best_epoch": training["best_epoch"],
        "seed": result["config"]["training"]["seed"],
        "git_commit": result["git_commit"],
    }


def _markdown(prefix: str, rows: list[dict]) -> str:
    lines = [
        f"# {prefix}",
        "",
        "| Model | Input | CE | Brier | ECE | Accuracy | Point RMSE | Train s | Params |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['input_dim']} | {row['cross_entropy']:.6f} | "
            f"{row['brier_score']:.6f} | {row['calibration_ece']:.6f} | "
            f"{row['accuracy']:.6f} | {row['rank_point_rmse']:.4f} | "
            f"{row['training_seconds']:.3f} | {row['parameters']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
