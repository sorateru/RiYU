"""Build and load leakage-safe GRP datasets."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import resource
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mahjong_ai.data.log import LOG_FORMAT, EventLog, parse_event_log
from mahjong_ai.data.mahjong_soul import DECODED_FORMAT, convert_decoded_match
from mahjong_ai.data.tenhou import convert_document, decode_archive_xml

from .config import ExperimentConfig
from .selection import load_selection_plan


DATASET_FORMAT = "riyu-grp-round-start/v1"
RELATIVE_SEATS = (0, 1, 2, 3)


@dataclass(frozen=True)
class BuildSummary:
    matches_seen: int
    matches_accepted: int
    matches_rejected: int
    rounds: int
    samples: int
    split_matches: dict[str, int]
    split_samples: dict[str, int]
    errors: dict[str, int]
    output_bytes: int
    elapsed_seconds: float
    peak_process_memory_bytes: int


def build_grp_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    input_type: str = "sqlite",
    max_matches: int = 0,
    seed: int = 20261211,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    selection_plan: str | Path | None = None,
) -> BuildSummary:
    """Create one reusable Parquet row per round-start and player viewpoint."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    started = time.perf_counter()

    if input_type not in {"sqlite", "json-dir"}:
        raise ValueError("input_type must be sqlite or json-dir")
    if max_matches < 0:
        raise ValueError("max_matches must not be negative")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must be less than one")
    if selection_plan is not None and max_matches:
        raise ValueError("max_matches cannot be combined with selection_plan")

    source = Path(input_path)
    output = Path(output_path)
    plan_path = Path(selection_plan) if selection_plan is not None else None
    plan = load_selection_plan(plan_path) if plan_path is not None else None
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    pending_rows: list[dict[str, Any]] = []
    errors: Counter[str] = Counter()
    matches_seen = 0
    matches_accepted = 0
    rounds = 0
    samples = 0
    split_matches: Counter[str] = Counter()
    split_samples: Counter[str] = Counter()
    writer: pq.ParquetWriter | None = None
    parquet_metadata = {
        b"riyu_dataset": DATASET_FORMAT.encode(),
        b"split_seed": str(seed).encode(),
        b"split_fractions": json.dumps(
            {
                "train": train_fraction,
                "validation": validation_fraction,
                "test": 1 - train_fraction - validation_fraction,
            },
            sort_keys=True,
        ).encode(),
        b"selection_plan_sha256": _file_sha256(plan_path).encode() if plan_path else b"",
    }

    def flush() -> None:
        nonlocal writer
        if not pending_rows:
            return
        table = pa.Table.from_pylist(pending_rows)
        if writer is None:
            schema = table.schema.with_metadata(parquet_metadata)
            writer = pq.ParquetWriter(output, schema, compression="zstd")
        table = table.cast(writer.schema.remove_metadata())
        writer.write_table(table, row_group_size=65_536)
        pending_rows.clear()

    selected_ids = set(plan) if plan is not None else None
    iterator = (
        _iter_sqlite_matches(source, selected_ids=selected_ids)
        if input_type == "sqlite"
        else _iter_json_matches(source)
    )
    try:
        for match_id, rounds_or_error in iterator:
            if max_matches and matches_seen >= max_matches:
                break
            matches_seen += 1
            if isinstance(rounds_or_error, Exception):
                errors[f"{type(rounds_or_error).__name__}: {str(rounds_or_error)[:160]}"] += 1
                continue
            try:
                assignment = plan.get(match_id) if plan is not None else None
                if plan is not None and assignment is None:
                    continue
                match_rows = _match_rows(
                    match_id,
                    rounds_or_error,
                    seed,
                    train_fraction,
                    validation_fraction,
                    split_override=assignment[0] if assignment else None,
                    split_index=assignment[1] if assignment else None,
                    selection_index=assignment[2] if assignment else None,
                    source_month=assignment[3] if assignment else None,
                )
            except Exception as error:
                errors[f"{type(error).__name__}: {str(error)[:160]}"] += 1
                continue
            if not match_rows:
                errors["ValueError: match has no valid rounds"] += 1
                continue
            pending_rows.extend(match_rows)
            matches_accepted += 1
            match_split = match_rows[0]["split"]
            match_samples = len(match_rows)
            split_matches[match_split] += 1
            split_samples[match_split] += match_samples
            samples += match_samples
            rounds += match_samples // 4
            if len(pending_rows) >= 65_536:
                flush()
        flush()
    finally:
        if writer is not None:
            writer.close()

    if samples == 0:
        raise RuntimeError("no valid GRP samples were generated")
    summary = BuildSummary(
        matches_seen=matches_seen,
        matches_accepted=matches_accepted,
        matches_rejected=matches_seen - matches_accepted,
        rounds=rounds,
        samples=samples,
        split_matches=dict(sorted(split_matches.items())),
        split_samples=dict(sorted(split_samples.items())),
        errors=dict(errors.most_common()),
        output_bytes=output.stat().st_size,
        elapsed_seconds=time.perf_counter() - started,
        peak_process_memory_bytes=_peak_process_memory_bytes(),
    )
    manifest = {
        "format": DATASET_FORMAT,
        "source": str(source.resolve()),
        "input_type": input_type,
        "output": output.name,
        "split_seed": seed,
        "selection_plan": str(plan_path) if plan_path else None,
        "selection_plan_sha256": _file_sha256(plan_path) if plan_path else None,
        "split_fractions": {
            "train": train_fraction,
            "validation": validation_fraction,
            "test": 1 - train_fraction - validation_fraction,
        },
        "summary": summary.__dict__,
        "sha256": _file_sha256(output),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _iter_sqlite_matches(
    path: Path,
    *,
    selected_ids: set[str] | None = None,
) -> Iterator[tuple[str, list[EventLog] | Exception]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        for raw_log_id, blob in connection.execute(
            "SELECT log_id, log_content FROM logs "
            "WHERE was_error = 0 AND is_tonpusen = 0 AND is_hirosima = 0 ORDER BY log_id"
        ):
            anonymous_id = hashlib.sha256(str(raw_log_id).encode()).hexdigest()
            if selected_ids is not None and anonymous_id not in selected_ids:
                continue
            try:
                converted = convert_document(decode_archive_xml(blob), str(raw_log_id))
                match_id = converted[0].log.log_id.rsplit("-r", 1)[0] if converted else anonymous_id
                yield match_id, [item.log for item in converted]
            except Exception as error:
                yield anonymous_id, error
    finally:
        connection.close()


def _iter_json_matches(path: Path) -> Iterator[tuple[str, list[EventLog]]]:
    """Read normalized event logs or locally decoded Mahjong Soul JSON."""

    if not path.is_dir():
        raise NotADirectoryError(path)
    grouped: dict[str, list[EventLog]] = defaultdict(list)
    for json_path in sorted(path.rglob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if raw.get("format") == LOG_FORMAT:
            logs = [parse_event_log(raw, default_log_id=json_path.stem)]
        elif raw.get("format") in {None, DECODED_FORMAT} and (
            isinstance(raw.get("records"), list) or isinstance(raw.get("actions"), list)
        ):
            logs = [parse_event_log(document) for document in convert_decoded_match(raw)]
        else:
            raise ValueError(f"unsupported replay JSON format: {json_path}")
        for log in logs:
            match_id = log.log_id.rsplit("-r", 1)[0]
            grouped[match_id].append(log)
    for match_id in sorted(grouped):
        yield match_id, sorted(grouped[match_id], key=lambda log: log.log_id)


def _match_rows(
    match_id: str,
    rounds: list[EventLog],
    seed: int,
    train_fraction: float,
    validation_fraction: float,
    *,
    split_override: str | None = None,
    split_index: int | None = None,
    selection_index: int | None = None,
    source_month: str | None = None,
) -> list[dict[str, Any]]:
    if not rounds:
        return []
    final_scores = rounds[0].final_scores
    if any(log.final_scores != final_scores for log in rounds):
        raise ValueError("inconsistent final scores across rounds")
    if sum(final_scores) % 100 != 0:
        raise ValueError("final scores are not expressed in 100-point units")
    starting_dealer = _starting_dealer(rounds)
    final_ranks = _ranks(final_scores, starting_dealer=starting_dealer)
    split = split_override or _stable_split(match_id, seed, train_fraction, validation_fraction)
    output: list[dict[str, Any]] = []
    previous_round = -1
    for log in rounds:
        starts = [stream[0] for stream in log.observations.values() if stream]
        if len(starts) != 4 or any(event.get("type") != "round_start" for event in starts):
            raise ValueError("round is missing one or more round_start observations")
        public = starts[0]
        if any(event.get("round") != public.get("round") or event.get("scores") != public.get("scores") for event in starts[1:]):
            raise ValueError("round_start public state differs by observer")
        scores = tuple(int(value) for value in public["scores"])
        if len(scores) != 4:
            raise ValueError("round_start must contain four scores")
        info = public["round"]
        wind = str(info["wind"])
        hand_number = int(info["hand_number"])
        cumulative_round = _cumulative_round(wind, hand_number)
        if cumulative_round < previous_round:
            raise ValueError("cumulative round number moved backwards")
        previous_round = cumulative_round
        dealer = int(info["dealer"])
        honba = int(info["honba"])
        riichi_points = int(info["riichi_sticks"]) * 1000
        if not 0 <= dealer < 4 or honba < 0 or riichi_points < 0:
            raise ValueError("invalid round metadata")
        current_ranks = _ranks(scores, starting_dealer=starting_dealer)
        for observer in range(4):
            relative_scores = [scores[(observer + offset) % 4] for offset in RELATIVE_SEATS]
            output.append(
                {
                    "match_id": match_id,
                    "round_id": log.log_id,
                    "split": split,
                    "split_index": split_index if split_index is not None else -1,
                    "selection_index": selection_index if selection_index is not None else -1,
                    "source_month": source_month or "unknown",
                    "observer": observer,
                    "cumulative_round": cumulative_round,
                    "honba": honba,
                    "dealer_relative": (dealer - observer) % 4,
                    "riichi_points": riichi_points,
                    "score_self": relative_scores[0],
                    "score_right": relative_scores[1],
                    "score_across": relative_scores[2],
                    "score_left": relative_scores[3],
                    "diff_self": 0,
                    "diff_right": relative_scores[0] - relative_scores[1],
                    "diff_across": relative_scores[0] - relative_scores[2],
                    "diff_left": relative_scores[0] - relative_scores[3],
                    "current_rank": current_ranks[observer],
                    "final_rank": final_ranks[observer],
                    "final_rank_self": final_ranks[observer],
                    "final_rank_right": final_ranks[(observer + 1) % 4],
                    "final_rank_across": final_ranks[(observer + 2) % 4],
                    "final_rank_left": final_ranks[(observer + 3) % 4],
                }
            )
    return output


def _cumulative_round(wind: str, hand_number: int) -> int:
    winds = {"east": 0, "south": 1, "west": 2, "north": 3}
    if wind not in winds or not 1 <= hand_number <= 4:
        raise ValueError(f"unsupported round: {wind} {hand_number}")
    return winds[wind] * 4 + hand_number


def _starting_dealer(rounds: list[EventLog]) -> int:
    for log in rounds:
        if not log.observations.get(0):
            continue
        event = log.observations[0][0]
        info = event.get("round", {})
        if info.get("wind") == "east" and int(info.get("hand_number", 0)) == 1:
            return int(info["dealer"])
    # Legacy isolated-round fixtures and partial logs do not establish the
    # starting seat.  Existing Tenhou archives normalize the starting East to 0.
    return 0


def _ranks(
    scores: Iterable[int],
    *,
    starting_dealer: int = 0,
) -> tuple[int, int, int, int]:
    values = tuple(scores)
    if len(values) != 4:
        raise ValueError("ranking requires four scores")
    if not 0 <= starting_dealer < 4:
        raise ValueError("starting_dealer must be between zero and three")
    priority = {(starting_dealer + offset) % 4: offset for offset in range(4)}
    order = sorted(range(4), key=lambda seat: (-values[seat], priority[seat]))
    result = [0] * 4
    for rank, seat in enumerate(order, start=1):
        result[seat] = rank
    return tuple(result)  # type: ignore[return-value]


def _stable_split(match_id: str, seed: int, train: float, validation: float) -> str:
    digest = hashlib.sha256(f"{seed}:{match_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < train:
        return "train"
    if value < train + validation:
        return "validation"
    return "test"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class GRPDataModule:
    """Read only required Parquet columns and materialize compact NumPy arrays."""

    SCORE_COLUMNS = ("score_self", "score_right", "score_across", "score_left")
    DIFF_COLUMNS = ("diff_right", "diff_across", "diff_left")
    ALL_RANK_COLUMNS = (
        "final_rank_self",
        "final_rank_right",
        "final_rank_across",
        "final_rank_left",
    )

    def __init__(self, config: ExperimentConfig) -> None:
        import pyarrow.parquet as pq

        self.config = config
        self.path = Path(config.dataset)
        self._parquet = pq.ParquetFile(self.path, memory_map=True)
        metadata = self._parquet.schema_arrow.metadata or {}
        if metadata.get(b"riyu_dataset", b"").decode() != DATASET_FORMAT:
            raise ValueError(f"not a {DATASET_FORMAT} dataset: {self.path}")
        self.feature_names = self._feature_names()
        self.last_load_stats: dict[str, dict[str, Any]] = {}
        requested = config.training.loader_mode
        self.loader_mode = "in_memory" if requested == "auto" else requested

    def split_arrays(self, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        started = __import__("time").perf_counter()
        before = _current_process_memory_bytes()
        if self.loader_mode == "row_group":
            features, labels, metadata = self._read_row_groups(split)
        else:
            features, labels, metadata = self._read_in_memory(split)
        if not len(labels):
            raise ValueError(f"dataset split {split!r} is empty")
        self.last_load_stats[split] = {
            "mode": self.loader_mode,
            "seconds": __import__("time").perf_counter() - started,
            "rows": int(len(labels)),
            "matches": int(len(np.unique(metadata["match_id"]))),
            "array_bytes": int(features.nbytes + labels.nbytes + sum(value.nbytes for value in metadata.values())),
            "rss_delta_bytes": max(0, _current_process_memory_bytes() - before),
        }
        return features, labels, metadata

    def dataset_info(self) -> dict[str, Any]:
        manifest_path = self.path.with_suffix(".manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            samples = manifest["summary"]["split_samples"]
            matches = manifest["summary"]["split_matches"]
        else:
            import pyarrow.parquet as pq

            columns = ["split", "selection_index"] if "selection_index" in self._parquet.schema_arrow.names else ["split", "match_id"]
            table = pq.read_table(self.path, columns=columns, memory_map=True)
            split_values = table["split"].to_numpy(zero_copy_only=False)
            match_values = table[columns[1]].to_numpy(zero_copy_only=False)
            samples = Counter(map(str, split_values))
            matches = {
                split: int(len(np.unique(match_values[split_values == split])))
                for split in sorted(samples)
            }
        parquet_metadata = self._parquet.schema_arrow.metadata or {}
        return {
            "path": str(self.path.resolve()),
            "bytes": self.path.stat().st_size,
            "sha256": _file_sha256(self.path),
            "samples": dict(sorted(samples.items())),
            "matches": dict(sorted(matches.items())),
            "feature_names": self.feature_names,
            "input_dim": len(self.feature_names),
            "loader_mode": self.loader_mode,
            "load_stats": self.last_load_stats,
            "selection_plan_sha256": parquet_metadata.get(b"selection_plan_sha256", b"").decode() or None,
        }

    def _feature_names(self) -> list[str]:
        cfg = self.config.features
        names: list[str] = []
        if cfg.round_number:
            names.append("cumulative_round")
        if cfg.honba:
            names.append("honba")
        if cfg.dealer:
            names.extend(f"dealer_relative_{index}" for index in range(4))
        if cfg.riichi_sticks:
            names.append("riichi_points")
        if cfg.scores:
            names.extend(self.SCORE_COLUMNS)
        if cfg.score_differences:
            names.extend(self.DIFF_COLUMNS)
        if cfg.current_rank:
            names.extend(f"current_rank_{rank}" for rank in range(1, 5))
        if not names:
            raise ValueError("at least one feature must be enabled")
        return names

    def _required_columns(self) -> list[str]:
        cfg = self.config.features
        columns = {"split", "cumulative_round", "current_rank", "diff_right", "diff_across", "diff_left", "dealer_relative"}
        if "selection_index" in self._parquet.schema_arrow.names:
            columns.update(("selection_index", "split_index"))
        else:
            columns.add("match_id")
        if cfg.honba:
            columns.add("honba")
        if cfg.riichi_sticks:
            columns.add("riichi_points")
        if cfg.scores:
            columns.update(self.SCORE_COLUMNS)
        if self.config.model.output_structure == "self_rank":
            columns.add("final_rank")
        else:
            columns.update(self.ALL_RANK_COLUMNS)
        return sorted(columns)

    def _filter(self, table: Any, split: str) -> Any:
        import pyarrow.compute as pc

        mask = pc.equal(table["split"], split)
        train_limit = self.config.training.max_train_matches
        legacy_limit = self.config.training.max_matches_per_split
        limit = train_limit if split == "train" and train_limit is not None else legacy_limit
        if limit is not None and "split_index" in table.schema.names:
            mask = pc.and_(mask, pc.less(table["split_index"], limit))
        filtered = table.filter(mask)
        if limit is not None and "split_index" not in table.schema.names and len(filtered):
            ids = filtered["match_id"].to_numpy(zero_copy_only=False)
            allowed = set(sorted(set(ids.tolist()))[:limit])
            filtered = filtered.filter(pc.is_in(filtered["match_id"], value_set=__import__("pyarrow").array(list(allowed))))
        return filtered

    def _read_in_memory(self, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        import pyarrow.parquet as pq

        table = pq.read_table(self.path, columns=self._required_columns(), memory_map=True)
        return self._encode_table(self._filter(table, split))

    def _read_row_groups(self, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        feature_parts: list[np.ndarray] = []
        label_parts: list[np.ndarray] = []
        metadata_parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for batch in self._parquet.iter_batches(batch_size=65_536, columns=self._required_columns()):
            filtered = self._filter(batch, split)
            if not len(filtered):
                continue
            features, labels, metadata = self._encode_table(filtered)
            feature_parts.append(features)
            label_parts.append(labels)
            for key, values in metadata.items():
                metadata_parts[key].append(values)
        if not label_parts:
            return np.empty((0, len(self.feature_names)), dtype=np.float32), np.empty(0, dtype=np.int64), {}
        return (
            np.concatenate(feature_parts),
            np.concatenate(label_parts),
            {key: np.concatenate(parts) for key, parts in metadata_parts.items()},
        )

    def _encode_table(self, table: Any) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        cfg = self.config.features
        columns: list[np.ndarray] = []
        if cfg.round_number:
            columns.append(self._numeric(table, "cumulative_round"))
        if cfg.honba:
            columns.append(self._numeric(table, "honba"))
        if cfg.dealer:
            values = self._numeric(table, "dealer_relative").astype(np.int64)
            columns.extend((values == index).astype(np.float32) for index in range(4))
        if cfg.riichi_sticks:
            columns.append(self._points(table, "riichi_points", center=False))
        if cfg.scores:
            columns.extend(self._points(table, column, center=True) for column in self.SCORE_COLUMNS)
        if cfg.score_differences:
            columns.extend(self._points(table, column, center=False) for column in self.DIFF_COLUMNS)
        if cfg.current_rank:
            values = self._numeric(table, "current_rank").astype(np.int64)
            columns.extend((values == rank).astype(np.float32) for rank in range(1, 5))
        features = np.stack(columns, axis=1).astype(np.float32, copy=False)
        if self.config.model.output_structure == "self_rank":
            labels = self._numeric(table, "final_rank").astype(np.int64) - 1
        else:
            labels = np.stack(
                [self._numeric(table, column).astype(np.int64) - 1 for column in self.ALL_RANK_COLUMNS],
                axis=1,
            )
        match_column = "selection_index" if "selection_index" in table.schema.names else "match_id"
        metadata = {
            "match_id": self._array(table, match_column),
            **{
                key: self._numeric(table, key)
                for key in (
                    "cumulative_round",
                    "current_rank",
                    "diff_right",
                    "diff_across",
                    "diff_left",
                    "dealer_relative",
                )
            },
        }
        return features, labels, metadata

    @staticmethod
    def _array(table: Any, name: str) -> np.ndarray:
        return np.asarray(table[name].to_numpy(zero_copy_only=False))

    def _numeric(self, table: Any, name: str) -> np.ndarray:
        return self._array(table, name).astype(np.float32, copy=False)

    def _points(self, table: Any, name: str, *, center: bool) -> np.ndarray:
        values = self._numeric(table, name)
        method = self.config.normalization.method
        if method == "none":
            return values
        if method == "centered_fixed" and center:
            values = values - 25_000.0
        return values / self.config.normalization.fixed_value


def _current_process_memory_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return 0


def _peak_process_memory_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)
