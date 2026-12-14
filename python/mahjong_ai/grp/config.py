"""Validated, serializable configuration for GRP experiments."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FeatureConfig:
    round_number: bool = True
    honba: bool = True
    dealer: bool = True
    riichi_sticks: bool = True
    scores: bool = True
    score_differences: bool = False
    current_rank: bool = False


@dataclass
class NormalizationConfig:
    method: str = "fixed_divisor"
    fixed_value: float = 100_000.0


@dataclass
class ModelConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [64, 64])
    activation: str = "relu"
    dropout: float = 0.0
    output_structure: str = "self_rank"


@dataclass
class TrainingConfig:
    loss: str = "cross_entropy"
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 50
    early_stopping: bool = True
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 1e-4
    seed: int = 42
    max_train_matches: int | None = None
    max_matches_per_split: int | None = None
    loader_mode: str = "auto"
    device: str = "auto"
    num_workers: int = 0
    checkpoint_every: int = 1


@dataclass
class EvaluationConfig:
    rewards: list[float] = field(default_factory=lambda: [90.0, 45.0, 0.0, -135.0])
    reward_systems: dict[str, list[float]] = field(default_factory=dict)
    calibration_bins: int = 10
    bootstrap_replicates: int = 500
    bootstrap_confidence: float = 0.95
    bootstrap_seed: int = 20261211
    point_difference_bins: list[int] = field(
        default_factory=lambda: [-30_000, -10_000, -3_000, 3_000, 10_000, 30_000]
    )


@dataclass
class ExperimentConfig:
    experiment_id: str = "grp"
    purpose: str = "GRP experiment"
    dataset: str = "artifacts/grp/dataset.parquet"
    output_root: str = "artifacts/grp/experiments"
    features: FeatureConfig = field(default_factory=FeatureConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        if not self.experiment_id or any(ch in self.experiment_id for ch in "/\\"):
            raise ValueError("experiment_id must be a non-empty filename-safe value")
        if self.normalization.method not in {"fixed_divisor", "centered_fixed", "none"}:
            raise ValueError("normalization.method must be fixed_divisor, centered_fixed, or none")
        if self.normalization.fixed_value <= 0:
            raise ValueError("normalization.fixed_value must be positive")
        if not self.model.hidden_dims or any(value <= 0 for value in self.model.hidden_dims):
            raise ValueError("model.hidden_dims must contain positive dimensions")
        if self.model.activation not in {"relu", "gelu", "silu", "tanh", "leaky_relu"}:
            raise ValueError("unsupported model.activation")
        if not 0.0 <= self.model.dropout < 1.0:
            raise ValueError("model.dropout must be in [0, 1)")
        if self.model.output_structure not in {"self_rank", "all_players_rank"}:
            raise ValueError("unsupported model.output_structure")
        if self.training.loss not in {"cross_entropy", "brier"}:
            raise ValueError("training.loss must be cross_entropy or brier")
        if self.training.learning_rate <= 0 or self.training.batch_size <= 0:
            raise ValueError("learning_rate and batch_size must be positive")
        if self.training.epochs <= 0 or self.training.early_stopping_patience <= 0:
            raise ValueError("epochs and early_stopping_patience must be positive")
        if self.training.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must not be negative")
        if self.training.num_workers < 0 or self.training.checkpoint_every <= 0:
            raise ValueError("num_workers must be non-negative and checkpoint_every positive")
        if self.training.max_matches_per_split is not None and self.training.max_matches_per_split <= 0:
            raise ValueError("max_matches_per_split must be positive or null")
        if self.training.max_train_matches is not None and self.training.max_train_matches <= 0:
            raise ValueError("max_train_matches must be positive or null")
        if self.training.max_train_matches is not None and self.training.max_matches_per_split is not None:
            raise ValueError("use max_train_matches or legacy max_matches_per_split, not both")
        if self.training.loader_mode not in {"auto", "in_memory", "row_group"}:
            raise ValueError("loader_mode must be auto, in_memory, or row_group")
        if self.training.device not in {"auto", "cpu", "mps"}:
            raise ValueError("training.device must be auto, cpu, or mps")
        if len(self.evaluation.rewards) != 4:
            raise ValueError("evaluation.rewards must contain four rank rewards")
        if any(len(rewards) != 4 for rewards in self.evaluation.reward_systems.values()):
            raise ValueError("every evaluation.reward_systems value must contain four rewards")
        if self.evaluation.calibration_bins <= 1:
            raise ValueError("evaluation.calibration_bins must be greater than one")
        if self.evaluation.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates must not be negative")
        if not 0 < self.evaluation.bootstrap_confidence < 1:
            raise ValueError("bootstrap_confidence must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(
    path: str | Path,
    *,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a JSON object")
    raw = copy.deepcopy(raw)
    for override in overrides or []:
        _apply_override(raw, override)
    config = ExperimentConfig(
        experiment_id=str(raw.get("experiment_id", "grp")),
        purpose=str(raw.get("purpose", "GRP experiment")),
        dataset=str(raw.get("dataset", "artifacts/grp/dataset.parquet")),
        output_root=str(raw.get("output_root", "artifacts/grp/experiments")),
        features=FeatureConfig(**raw.get("features", {})),
        normalization=NormalizationConfig(**raw.get("normalization", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
    )
    config.validate()
    return config


def _apply_override(raw: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override must use key=value: {override!r}")
    key, encoded = override.split("=", 1)
    if not key:
        raise ValueError("override key cannot be empty")
    try:
        value = json.loads(encoded)
    except json.JSONDecodeError:
        value = encoded
    target: dict[str, Any] = raw
    parts = key.split(".")
    for part in parts[:-1]:
        current = target.setdefault(part, {})
        if not isinstance(current, dict):
            raise ValueError(f"cannot override nested key below {part!r}")
        target = current
    target[parts[-1]] = value
