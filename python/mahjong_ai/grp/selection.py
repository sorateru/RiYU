"""Deterministic, year-balanced match selection plans for GRP datasets."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PLAN_FORMAT = "riyu-grp-selection-plan/v1"


@dataclass(frozen=True)
class PlanSummary:
    eligible_matches: int
    unique_source_hashes: int
    duplicate_source_rows: int
    excluded_previous_matches: int
    train_matches: int
    validation_matches: int
    test_matches: int
    monthly_counts: dict[str, dict[str, int]]
    output_bytes: int


def create_selection_plan(
    database: str | Path,
    output_path: str | Path,
    *,
    train_matches: int,
    validation_matches: int,
    test_matches: int,
    seed: int,
    exclude_dataset: str | Path | None = None,
) -> PlanSummary:
    """Create nested train prefixes and fixed validation/test sets.

    Eligible matches are sorted by a seeded hash within each source month and
    then interleaved round-robin across months.  Every prefix is consequently
    distributed across the year, and smaller training sets are strict subsets
    of larger ones.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    database = Path(database)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite selection plan: {output}")
    if min(train_matches, validation_matches, test_matches) <= 0:
        raise ValueError("all split sizes must be positive")
    excluded = _excluded_match_ids(Path(exclude_dataset)) if exclude_dataset else set()
    candidates, eligible, unique_hashes, duplicates = _eligible_matches(database, seed, excluded)
    required = train_matches + validation_matches + test_matches
    ordered = _interleave_months(candidates, required)
    if len(ordered) < required:
        raise ValueError(f"only {len(ordered)} matches are available; {required} requested")

    validation = ordered[:validation_matches]
    test = ordered[validation_matches : validation_matches + test_matches]
    train = ordered[validation_matches + test_matches : required]
    rows: list[dict[str, Any]] = []
    monthly: dict[str, Counter[str]] = defaultdict(Counter)
    global_index = 0
    for split, selected in (("validation", validation), ("test", test), ("train", train)):
        for split_index, (match_id, month, source_hash) in enumerate(selected):
            rows.append(
                {
                    "match_id": match_id,
                    "split": split,
                    "split_index": split_index,
                    "selection_index": global_index,
                    "source_month": month,
                    "source_hash": source_hash,
                }
            )
            monthly[month][split] += 1
            global_index += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    metadata = {
        b"riyu_plan": PLAN_FORMAT.encode(),
        b"seed": str(seed).encode(),
        b"excluded_dataset": str(exclude_dataset or "").encode(),
    }
    pq.write_table(table.replace_schema_metadata(metadata), output, compression="zstd")
    summary = PlanSummary(
        eligible_matches=eligible,
        unique_source_hashes=unique_hashes,
        duplicate_source_rows=duplicates,
        excluded_previous_matches=len(excluded),
        train_matches=len(train),
        validation_matches=len(validation),
        test_matches=len(test),
        monthly_counts={month: dict(sorted(counts.items())) for month, counts in sorted(monthly.items())},
        output_bytes=output.stat().st_size,
    )
    manifest = {
        "format": PLAN_FORMAT,
        "database": str(database),
        "database_bytes": database.stat().st_size,
        "seed": seed,
        "plan": output.name,
        "plan_sha256": _file_sha256(output),
        "exclude_dataset": str(exclude_dataset) if exclude_dataset else None,
        "exclude_dataset_sha256": _file_sha256(Path(exclude_dataset)) if exclude_dataset else None,
        "selection": {
            "method": "seeded-hash-within-month-round-robin",
            "validation_first": validation_matches,
            "test_next": test_matches,
            "nested_train_prefix": train_matches,
        },
        "summary": asdict(summary),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def load_selection_plan(path: str | Path) -> dict[str, tuple[str, int, int, str]]:
    import pyarrow.parquet as pq

    plan = Path(path)
    table = pq.read_table(
        plan,
        columns=["match_id", "split", "split_index", "selection_index", "source_month"],
    )
    metadata = table.schema.metadata or {}
    if metadata.get(b"riyu_plan", b"").decode() != PLAN_FORMAT:
        raise ValueError(f"not a {PLAN_FORMAT} plan: {plan}")
    data = table.to_pydict()
    return {
        str(match_id): (str(split), int(split_index), int(selection_index), str(month))
        for match_id, split, split_index, selection_index, month in zip(
            data["match_id"],
            data["split"],
            data["split_index"],
            data["selection_index"],
            data["source_month"],
            strict=True,
        )
    }


def _eligible_matches(
    database: Path,
    seed: int,
    excluded: set[str],
) -> tuple[dict[str, list[tuple[str, str, str]]], int, int, int]:
    by_month: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    seen_hashes: set[str] = set()
    duplicates = 0
    eligible = 0
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    try:
        cursor = connection.execute(
            "SELECT log_id, log_hash FROM logs "
            "WHERE was_error = 0 AND is_tonpusen = 0 AND is_hirosima = 0 ORDER BY log_id"
        )
        for raw_log_id, source_hash in cursor:
            eligible += 1
            source_hash = str(source_hash)
            if source_hash in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(source_hash)
            match_id = hashlib.sha256(str(raw_log_id).encode()).hexdigest()
            if match_id in excluded:
                continue
            month = str(raw_log_id)[:6]
            priority = hashlib.sha256(f"{seed}:{match_id}".encode()).hexdigest()
            by_month[month].append((priority, match_id, source_hash))
    finally:
        connection.close()
    for month in by_month:
        by_month[month].sort()
    candidates = {
        month: [(match_id, month, source_hash) for _priority, match_id, source_hash in values]
        for month, values in by_month.items()
    }
    return candidates, eligible, len(seen_hashes), duplicates


def _interleave_months(
    candidates: dict[str, list[tuple[str, str, str]]],
    limit: int,
) -> list[tuple[str, str, str]]:
    months = sorted(candidates)
    queues = {month: deque(candidates[month]) for month in months}
    output: list[tuple[str, str, str]] = []
    while len(output) < limit:
        progressed = False
        for month in months:
            if queues[month]:
                output.append(queues[month].popleft())
                progressed = True
                if len(output) == limit:
                    break
        if not progressed:
            break
    return output


def _excluded_match_ids(path: Path) -> set[str]:
    import pyarrow.parquet as pq

    if not path.is_file():
        raise FileNotFoundError(path)
    return set(map(str, pq.read_table(path, columns=["match_id"])["match_id"].unique().to_pylist()))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
