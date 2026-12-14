#!/usr/bin/env python3
"""Create a fixed, year-balanced GRP match selection plan."""

from __future__ import annotations

import argparse
import json

from mahjong_ai.grp.selection import create_selection_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-matches", type=int, default=100_000)
    parser.add_argument("--validation-matches", type=int, default=10_000)
    parser.add_argument("--test-matches", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--exclude-dataset")
    args = parser.parse_args()
    summary = create_selection_plan(
        args.database,
        args.output,
        train_matches=args.train_matches,
        validation_matches=args.validation_matches,
        test_matches=args.test_matches,
        seed=args.seed,
        exclude_dataset=args.exclude_dataset,
    )
    print(json.dumps(summary.__dict__, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
