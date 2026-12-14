#!/usr/bin/env python3
"""Plot GRP training and validation learning curves from epoch JSONL logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs: list[tuple[int, list[dict[str, float]]]] = []
    for log_path in sorted(args.experiment_root.glob(f"{args.prefix}-*/epochs.jsonl")):
        suffix = log_path.parent.name.removeprefix(f"{args.prefix}-")
        if not suffix.isdigit():
            continue
        epochs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        if epochs:
            runs.append((int(suffix), epochs))
    if not runs:
        raise FileNotFoundError(f"no epoch logs found for prefix {args.prefix!r}")

    runs.sort()
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for matches, epochs in runs:
        label = f"{matches:,} matches"
        axes[0].plot(
            [entry["epoch"] for entry in epochs],
            [entry["validation_cross_entropy"] for entry in epochs],
            label=label,
        )
        axes[1].plot(
            [entry["cumulative_optimizer_steps"] for entry in epochs],
            [entry["validation_cross_entropy"] for entry in epochs],
            label=label,
        )
    axes[0].set(xlabel="Epoch", ylabel="Validation cross entropy", title="By epoch")
    axes[1].set(xlabel="Optimizer steps", ylabel="Validation cross entropy", title="By optimizer steps")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
