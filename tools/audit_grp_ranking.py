#!/usr/bin/env python3
"""Audit Tenhou starting-seat tie order against final ``owari`` values."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from mahjong_ai.data.tenhou import _final_scores, decode_archive_xml
from mahjong_ai.grp.data import _ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--output")
    args = parser.parse_args()
    connection = sqlite3.connect(f"file:{Path(args.database).resolve()}?mode=ro", uri=True)
    first_dealers: Counter[int] = Counter()
    tie_matches = 0
    rank_mismatches = 0
    rows = 0
    try:
        cursor = connection.execute(
            "SELECT log_content FROM logs "
            "WHERE was_error = 0 AND is_tonpusen = 0 AND is_hirosima = 0 ORDER BY log_id LIMIT ?",
            (args.limit,),
        )
        for (blob,) in cursor:
            root = decode_archive_xml(blob)
            first = next(element for element in root if element.tag == "INIT")
            starting_dealer = int(first.attrib["oya"])
            first_dealers[starting_dealer] += 1
            scores = _final_scores(root)
            if len(set(scores)) < 4:
                tie_matches += 1
            end = next(element for element in reversed(list(root)) if "owari" in element.attrib)
            values = [float(value) for value in end.attrib["owari"].split(",")]
            placement_values = tuple(values[index] for index in range(1, 8, 2))
            observed_order = sorted(range(4), key=lambda seat: -placement_values[seat])
            calculated_ranks = _ranks(scores, starting_dealer=starting_dealer)
            calculated_order = sorted(range(4), key=lambda seat: calculated_ranks[seat])
            if observed_order != calculated_order:
                rank_mismatches += 1
            rows += 1
    finally:
        connection.close()
    result = {
        "matches": rows,
        "first_round_dealer_counts": dict(first_dealers),
        "matches_with_tied_final_scores": tie_matches,
        "rank_mismatches_against_owari": rank_mismatches,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
