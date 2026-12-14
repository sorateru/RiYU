from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from mahjong_ai.data.tenhou import convert_document
from mahjong_ai.grp.config import (
    EvaluationConfig,
    ExperimentConfig,
    FeatureConfig,
    NormalizationConfig,
    TrainingConfig,
)
from mahjong_ai.grp.data import DATASET_FORMAT, GRPDataModule, _match_rows, _stable_split
from mahjong_ai.grp.experiment import run_experiment
from mahjong_ai.grp.metrics import evaluate_probabilities
from mahjong_ai.grp.model import GRPMLP, grp_loss


def _converted_log():
    root = ET.fromstring(
        '<mjloggm><GO type="169"/><INIT seed="5,2,1,1,2,100" ten="300,250,250,200" '
        'oya="2" hai0="0,1,2,3,4,5,6,7,8,9,10,11,12" '
        'hai1="20,21,22,23,24,25,26,27,28,29,30,31,32" '
        'hai2="40,41,42,43,44,45,46,47,48,49,50,51,53" '
        'hai3="60,61,62,63,64,65,66,67,68,69,70,71,72"/>'
        '<AGARI owari="310,10,260,10,240,-10,190,-10"/></mjloggm>'
    )
    return convert_document(root, "grp-fixture")[0].log


def _write_dataset(path, rows) -> None:
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata({b"riyu_dataset": DATASET_FORMAT.encode()})
    pq.write_table(table, path)


def test_grp_rows_use_relative_seats_and_service_tie_order() -> None:
    rows = _match_rows("match", [_converted_log()], 1, 0.8, 0.1)
    assert len(rows) == 4
    observer_one = rows[1]
    assert observer_one["cumulative_round"] == 6
    assert observer_one["honba"] == 2
    assert observer_one["riichi_points"] == 1000
    assert observer_one["dealer_relative"] == 1
    assert [observer_one[key] for key in ("score_self", "score_right", "score_across", "score_left")] == [
        25_000,
        25_000,
        20_000,
        30_000,
    ]
    # Equal 25k scores retain ascending starting-seat priority.
    assert observer_one["current_rank"] == 2
    assert rows[2]["current_rank"] == 3


def test_grp_feature_ablation_dimensions_and_fixed_normalization(tmp_path) -> None:
    rows = _match_rows("match", [_converted_log()], 1, 0.8, 0.1)
    for row in rows:
        row["split"] = "train"
    path = tmp_path / "grp.parquet"
    _write_dataset(path, rows)
    expected = {(False, False): 11, (True, False): 14, (False, True): 15, (True, True): 18}
    for (differences, rank), dimension in expected.items():
        config = ExperimentConfig(
            dataset=str(path),
            features=FeatureConfig(score_differences=differences, current_rank=rank),
            normalization=NormalizationConfig(fixed_value=100_000),
        )
        module = GRPDataModule(config)
        features, labels, _ = module.split_arrays("train")
        assert features.shape == (4, dimension)
        assert labels.shape == (4,)
    # riichi points and scores share the exact same divisor.
    base = GRPDataModule(ExperimentConfig(dataset=str(path)))
    features, _, _ = base.split_arrays("train")
    assert np.isclose(features[0, 6], 0.01)
    assert np.isclose(features[0, 7], 0.30)


def test_grp_split_is_match_stable_and_seeded() -> None:
    assert _stable_split("same-match", 9, 0.8, 0.1) == _stable_split("same-match", 9, 0.8, 0.1)
    assert _stable_split("same-match", 9, 0.8, 0.1) in {"train", "validation", "test"}


def test_grp_model_supports_output_and_loss_variants() -> None:
    model = GRPMLP(11, ExperimentConfig().model)
    logits = model(torch.zeros(3, 11))
    assert logits.shape == (3, 4)
    targets = torch.tensor([0, 1, 2])
    assert torch.isfinite(grp_loss(logits, targets, "cross_entropy"))
    assert torch.isfinite(grp_loss(logits, targets, "brier"))


def test_grp_metrics_include_segments_and_external_rewards() -> None:
    probabilities = np.asarray([[0.7, 0.2, 0.05, 0.05], [0.1, 0.2, 0.3, 0.4]])
    targets = np.asarray([0, 3])
    metadata = {
        "match_id": np.asarray([10, 11]),
        "cumulative_round": np.asarray([1, 6]),
        "current_rank": np.asarray([1, 4]),
        "diff_right": np.asarray([1000, -5000]),
        "diff_across": np.asarray([2000, -1000]),
        "diff_left": np.asarray([3000, -3000]),
        "dealer_relative": np.asarray([0, 2]),
    }
    result = evaluate_probabilities(
        probabilities,
        targets,
        metadata,
        rewards=[90, 45, 0, -135],
        calibration_bins=5,
        point_difference_bins=[-10_000, -3_000, 3_000, 10_000],
        bootstrap_replicates=10,
    )
    assert result["cross_entropy"] > 0
    assert result["rank_point_rmse"] > 0
    assert set(result["segments"]) == {
        "cumulative_round",
        "current_rank",
        "point_difference",
        "wind",
        "dealer",
    }
    assert result["rank_accuracy"]["4"]["brier_score"] >= 0
    assert len(result["rank_accuracy"]["4"]["reliability"]) == 5
    assert result["bootstrap"]["unit"] == "match"


def test_grp_row_group_and_in_memory_loaders_match(tmp_path) -> None:
    rows = []
    for split_index, split in enumerate(("train", "validation", "test")):
        match_rows = _match_rows(
            f"match-{split}",
            [_converted_log()],
            1,
            0.8,
            0.1,
            split_override=split,
            split_index=split_index,
            selection_index=split_index,
            source_month="202001",
        )
        rows.extend(match_rows)
    path = tmp_path / "grp.parquet"
    _write_dataset(path, rows)
    arrays = []
    for mode in ("in_memory", "row_group"):
        config = ExperimentConfig(
            dataset=str(path),
            features=FeatureConfig(score_differences=True),
            training=TrainingConfig(loader_mode=mode),
        )
        arrays.append(GRPDataModule(config).split_arrays("train"))
    for left, right in zip(arrays[0], arrays[1], strict=True):
        if isinstance(left, dict):
            assert left.keys() == right.keys()
            assert all(np.array_equal(left[key], right[key]) for key in left)
        else:
            assert np.array_equal(left, right)


def test_grp_resume_matches_uninterrupted_cpu_training(tmp_path) -> None:
    rows = []
    split_sizes = {"train": 6, "validation": 3, "test": 3}
    selection_index = 0
    for split, matches in split_sizes.items():
        for split_index in range(matches):
            rows.extend(
                _match_rows(
                    f"{split}-{split_index}",
                    [_converted_log()],
                    1,
                    0.8,
                    0.1,
                    split_override=split,
                    split_index=split_index,
                    selection_index=selection_index,
                    source_month="202001",
                )
            )
            selection_index += 1
    dataset = tmp_path / "resume.parquet"
    _write_dataset(dataset, rows)

    def config(experiment_id: str, epochs: int) -> ExperimentConfig:
        return ExperimentConfig(
            experiment_id=experiment_id,
            dataset=str(dataset),
            output_root=str(tmp_path / "runs"),
            features=FeatureConfig(score_differences=True),
            training=TrainingConfig(
                epochs=epochs,
                early_stopping=False,
                batch_size=8,
                seed=17,
                device="cpu",
                loader_mode="row_group",
            ),
            evaluation=EvaluationConfig(bootstrap_replicates=0),
        )

    uninterrupted = run_experiment(config("continuous", 4))
    first_half = run_experiment(config("resumed", 2))
    assert first_half["test"] is None
    resumed = run_experiment(config("resumed", 4), resume=True)
    assert uninterrupted["training"]["optimizer_steps"] == resumed["training"]["optimizer_steps"]
    continuous_state = torch.load(
        tmp_path / "runs/continuous/checkpoint-last.pt", weights_only=False
    )["model"]
    resumed_state = torch.load(tmp_path / "runs/resumed/checkpoint-last.pt", weights_only=False)[
        "model"
    ]
    assert continuous_state.keys() == resumed_state.keys()
    assert all(torch.equal(continuous_state[key], resumed_state[key]) for key in continuous_state)
