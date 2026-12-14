#!/usr/bin/env python3
"""Compute paired match-bootstrap differences between two GRP predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mahjong_ai.grp.metrics import paired_bootstrap_difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions_a")
    parser.add_argument("predictions_b")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    a = np.load(args.predictions_a)
    b = np.load(args.predictions_b)
    if not np.array_equal(a["targets"], b["targets"]):
        raise ValueError("prediction targets differ")
    if not np.array_equal(a["match_ids"], b["match_ids"]):
        raise ValueError("prediction match ordering differs")
    result = paired_bootstrap_difference(
        a["probabilities"],
        b["probabilities"],
        a["targets"],
        a["match_ids"],
        replicates=args.replicates,
        confidence=args.confidence,
        seed=args.seed,
    )
    result["a"] = str(args.predictions_a)
    result["b"] = str(args.predictions_b)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
