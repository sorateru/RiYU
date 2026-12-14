#!/usr/bin/env python3
"""Build a reusable GRP round-start dataset from existing local replays."""

from __future__ import annotations

import argparse
import json

from mahjong_ai.grp.data import build_grp_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-type", choices=("sqlite", "json-dir"), default="sqlite")
    parser.add_argument("--max-matches", type=int, default=0, help="0 means all matches")
    parser.add_argument("--split-seed", type=int, default=20261211)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--selection-plan")
    args = parser.parse_args()
    summary = build_grp_dataset(
        args.input,
        args.output,
        input_type=args.input_type,
        max_matches=args.max_matches,
        seed=args.split_seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        selection_plan=args.selection_plan,
    )
    print(json.dumps(summary.__dict__, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
