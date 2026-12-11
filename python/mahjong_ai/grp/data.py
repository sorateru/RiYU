"""Build and load leakage-safe GRP datasets."""

from __future__ import annotations

import hashlib
import json
import sqlite3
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


def build_grp_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    input_type: str = "sqlite",
    max_matches: int = 0,
    seed: int = 20261211,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> BuildSummary:
    """Create one reusable Parquet row per round-start and player viewpoint."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    if input_type not in {"sqlite", "json-dir"}:
        raise ValueError("input_type must be sqlite or json-dir")
    if max_matches < 0:
        raise ValueError("max_matches must not be negative")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must be less than one")

    source = Path(input_path)
    output = Path(output_path)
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

    iterator = _iter_sqlite_matches(source) if input_type == "sqlite" else _iter_json_matches(source)
    try:
        for match_id, rounds_or_error in iterator:
            if max_matches and matches_seen >= max_matches:
                break
            matches_seen += 1
            if isinstance(rounds_or_error, Exception):
                errors[f"{type(rounds_or_error).__name__}: {str(rounds_or_error)[:160]}"] += 1
                continue
            try:
                match_rows = _match_rows(
                    match_id, rounds_or_error, seed, train_fraction, validation_fraction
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
    )
    manifest = {
        "format": DATASET_FORMAT,
        "source": str(source.resolve()),
        "input_type": input_type,
        "output": output.name,
        "split_seed": seed,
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


def _iter_sqlite_matches(path: Path) -> Iterator[tuple[str, list[EventLog] | Exception]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        for raw_log_id, blob in connection.execute(
            "SELECT log_id, log_content FROM logs "
            "WHERE was_error = 0 AND is_tonpusen = 0 AND is_hirosima = 0 ORDER BY log_id"
        ):
            anonymous_id = hashlib.sha256(str(raw_log_id).encode()).hexdigest()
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
) -> list[dict[str, Any]]:
    if not rounds:
        return []
    final_scores = rounds[0].final_scores
    if any(log.final_scores != final_scores for log in rounds):
        raise ValueError("inconsistent final scores across rounds")
    if sum(final_scores) % 100 != 0:
        raise ValueError("final scores are not expressed in 100-point units")
    final_ranks = _ranks(final_scores)
    split = _stable_split(match_id, seed, train_fraction, validation_fraction)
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
        current_ranks = _ranks(scores)
        for observer in range(4):
            relative_scores = [scores[(observer + offset) % 4] for offset in RELATIVE_SEATS]
            output.append(
                {
                    "match_id": match_id,
                    "round_id": log.log_id,
                    "split": split,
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


def _ranks(scores: Iterable[int]) -> tuple[int, int, int, int]:
    values = tuple(scores)
    if len(values) != 4:
        raise ValueError("ranking requires four scores")
    order = sorted(range(4), key=lambda seat: (-values[seat], seat))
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
    """Load a reusable raw dataset and materialize configured feature arrays."""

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
        table = pq.read_table(self.path)
        metadata = table.schema.metadata or {}
        if metadata.get(b"riyu_dataset", b"").decode() != DATASET_FORMAT:
            raise ValueError(f"not a {DATASET_FORMAT} dataset: {self.path}")
        self._data = table.to_pydict()
        self.feature_names = self._feature_names()

    def split_arrays(self, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        indices = np.flatnonzero(np.asarray(self._data["split"], dtype=object) == split)
        limit = self.config.training.max_matches_per_split
        if limit is not None:
            allowed = sorted({self._data["match_id"][index] for index in indices})[:limit]
            allowed_set = set(allowed)
            indices = np.asarray([index for index in indices if self._data["match_id"][index] in allowed_set])
        if indices.size == 0:
            raise ValueError(f"dataset split {split!r} is empty")
        features = self._encode_features(indices)
        if self.config.model.output_structure == "self_rank":
            labels = np.asarray([self._data["final_rank"][index] - 1 for index in indices], dtype=np.int64)
        else:
            labels = np.asarray(
                [[self._data[column][index] - 1 for column in self.ALL_RANK_COLUMNS] for index in indices],
                dtype=np.int64,
            )
        metadata = {
            key: np.asarray([self._data[key][index] for index in indices])
            for key in (
                "match_id",
                "cumulative_round",
                "current_rank",
                "diff_right",
                "diff_across",
                "diff_left",
                "dealer_relative",
            )
        }
        return features, labels, metadata

    def dataset_info(self) -> dict[str, Any]:
        matches = Counter()
        samples = Counter(self._data["split"])
        for match_id, split in zip(self._data["match_id"], self._data["split"], strict=True):
            matches[(split, match_id)] = 1
        return {
            "path": str(self.path.resolve()),
            "bytes": self.path.stat().st_size,
            "sha256": _file_sha256(self.path),
            "samples": dict(sorted(samples.items())),
            "matches": {
                split: sum(1 for split_name, _match in matches if split_name == split)
                for split in sorted(samples)
            },
            "feature_names": self.feature_names,
            "input_dim": len(self.feature_names),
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

    def _encode_features(self, indices: np.ndarray) -> np.ndarray:
        cfg = self.config.features
        columns: list[np.ndarray] = []
        if cfg.round_number:
            columns.append(self._numeric("cumulative_round", indices))
        if cfg.honba:
            columns.append(self._numeric("honba", indices))
        if cfg.dealer:
            values = self._numeric("dealer_relative", indices).astype(np.int64)
            columns.extend((values == index).astype(np.float32) for index in range(4))
        if cfg.riichi_sticks:
            columns.append(self._points("riichi_points", indices, center=False))
        if cfg.scores:
            columns.extend(self._points(column, indices, center=True) for column in self.SCORE_COLUMNS)
        if cfg.score_differences:
            columns.extend(self._points(column, indices, center=False) for column in self.DIFF_COLUMNS)
        if cfg.current_rank:
            values = self._numeric("current_rank", indices).astype(np.int64)
            columns.extend((values == rank).astype(np.float32) for rank in range(1, 5))
        return np.stack(columns, axis=1).astype(np.float32, copy=False)

    def _numeric(self, name: str, indices: np.ndarray) -> np.ndarray:
        return np.asarray([self._data[name][index] for index in indices], dtype=np.float32)

    def _points(self, name: str, indices: np.ndarray, *, center: bool) -> np.ndarray:
        values = self._numeric(name, indices)
        method = self.config.normalization.method
        if method == "none":
            return values
        if method == "centered_fixed" and center:
            values = values - 25_000.0
        return values / self.config.normalization.fixed_value
