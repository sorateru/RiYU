#!/usr/bin/env python3
"""Benchmark one GRP Parquet loading strategy in an isolated process."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from mahjong_ai.grp.config import load_experiment_config
from mahjong_ai.grp.data import GRPDataModule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--mode", choices=("in_memory", "row_group"), required=True)
    parser.add_argument("--train-matches", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_experiment_config(
        args.config,
        overrides=[
            f"training.loader_mode={json.dumps(args.mode)}",
            f"training.max_train_matches={args.train_matches}",
        ],
    )
    started = time.perf_counter()
    data = GRPDataModule(config)
    train_x, train_y, _ = data.split_arrays("train")
    validation_x, validation_y, _ = data.split_arrays("validation")
    elapsed = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    result = {
        "mode": args.mode,
        "train_matches": args.train_matches,
        "train_rows": len(train_y),
        "validation_rows": len(validation_y),
        "seconds": elapsed,
        "peak_process_memory_bytes": int(peak),
        "array_bytes": int(train_x.nbytes + train_y.nbytes + validation_x.nbytes + validation_y.nbytes),
        "load_stats": data.last_load_stats,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
