#!/usr/bin/env python3
"""Aggregate repeated GRP runs into mean and sample standard deviation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "cross_entropy",
    "brier_score",
    "accuracy",
    "rank_point_rmse",
    "rank_point_mae",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", required=True, help="output prefix without extension")
    args = parser.parse_args()
    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.results]
    values = {
        metric: np.asarray([run[args.split][metric] for run in runs], dtype=float)
        for metric in METRICS
    }
    summary = {
        "split": args.split,
        "runs": len(runs),
        "experiment_ids": [run["experiment_id"] for run in runs],
        "seeds": [run["config"]["training"]["seed"] for run in runs],
        "metrics": {
            metric: {
                "mean": float(items.mean()),
                "standard_deviation": float(items.std(ddof=1)) if len(items) > 1 else 0.0,
                "values": items.tolist(),
            }
            for metric, items in values.items()
        },
    }
    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [f"# GRP aggregate ({args.split})", "", "| Metric | Mean | Sample SD |", "|---|---:|---:|"]
    for metric in METRICS:
        entry = summary["metrics"][metric]
        lines.append(f"| {metric} | {entry['mean']:.6f} | {entry['standard_deviation']:.6f} |")
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
