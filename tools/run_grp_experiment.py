#!/usr/bin/env python3
"""Run one configured GRP training and evaluation experiment."""

from __future__ import annotations

import argparse
import json

from mahjong_ai.grp.config import load_experiment_config
from mahjong_ai.grp.experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=JSON_VALUE",
        help="override a dotted config key; may be repeated",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="explicitly unlock the final test split; normal comparisons use validation only",
    )
    parser.add_argument("--reuse-complete", action="store_true")
    args = parser.parse_args()
    config = load_experiment_config(args.config, overrides=args.set)
    result = run_experiment(
        config,
        resume=args.resume,
        evaluate_test=args.evaluate_test,
        reuse_complete=args.reuse_complete,
    )
    print(
        json.dumps(
            {
                "experiment_id": result["experiment_id"],
                "validation": result["validation"],
                "test": result["test"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
