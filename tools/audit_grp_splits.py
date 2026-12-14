#!/usr/bin/env python3
"""Audit GRP selection-plan, dataset split, and prior-evaluation isolation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("dataset")
    parser.add_argument("--excluded-dataset")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = pq.read_table(args.plan, columns=["match_id", "split", "selection_index"])
    plan_ids = list(map(str, plan["match_id"].to_pylist()))
    plan_splits = list(map(str, plan["split"].to_pylist()))
    plan_indices = list(map(int, plan["selection_index"].to_pylist()))
    split_ids = {
        split: {match_id for match_id, value in zip(plan_ids, plan_splits, strict=True) if value == split}
        for split in sorted(set(plan_splits))
    }
    dataset = pq.read_table(args.dataset, columns=["split", "selection_index"])
    dataset_splits = list(map(str, dataset["split"].unique().to_pylist()))
    dataset_indices = {
        split: set(
            map(
                int,
                dataset.filter(pc.equal(dataset["split"], split))[
                    "selection_index"
                ].unique().to_pylist(),
            )
        )
        for split in dataset_splits
    }
    plan_index_by_split = {
        split: {index for index, value in zip(plan_indices, plan_splits, strict=True) if value == split}
        for split in split_ids
    }
    excluded_overlap = 0
    if args.excluded_dataset:
        excluded = set(
            map(
                str,
                pq.read_table(args.excluded_dataset, columns=["match_id"])["match_id"].unique().to_pylist(),
            )
        )
        excluded_overlap = len(excluded.intersection(plan_ids))
    result = {
        "plan_rows": len(plan_ids),
        "plan_unique_matches": len(set(plan_ids)),
        "plan_unique_selection_indices": len(set(plan_indices)),
        "split_matches": {split: len(ids) for split, ids in split_ids.items()},
        "split_pairwise_overlap": {
            f"{left}:{right}": len(split_ids[left] & split_ids[right])
            for index, left in enumerate(sorted(split_ids))
            for right in sorted(split_ids)[index + 1 :]
        },
        "dataset_matches": {split: len(indices) for split, indices in dataset_indices.items()},
        "dataset_plan_index_mismatch": {
            split: len(dataset_indices.get(split, set()) ^ indices)
            for split, indices in plan_index_by_split.items()
        },
        "excluded_previous_overlap": excluded_overlap,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
