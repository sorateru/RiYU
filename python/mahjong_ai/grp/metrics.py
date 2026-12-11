"""Probability, calibration, reward, and segmented GRP metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def evaluate_probabilities(
    probabilities: np.ndarray,
    targets: np.ndarray,
    metadata: dict[str, np.ndarray],
    *,
    rewards: list[float],
    calibration_bins: int,
    point_difference_bins: list[int],
) -> dict[str, Any]:
    if probabilities.ndim == 3:
        probabilities = probabilities[:, 0, :]
        targets = targets[:, 0]
    probabilities = np.clip(probabilities.astype(np.float64), 1e-12, 1.0)
    targets = targets.astype(np.int64)
    rows = np.arange(len(targets))
    one_hot = np.eye(4, dtype=np.float64)[targets]
    predictions = probabilities.argmax(axis=1)
    reward_values = np.asarray(rewards, dtype=np.float64)
    expected_points = probabilities @ reward_values
    observed_points = reward_values[targets]
    result: dict[str, Any] = {
        "samples": int(len(targets)),
        "cross_entropy": float(-np.log(probabilities[rows, targets]).mean()),
        "brier_score": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "accuracy": float((predictions == targets).mean()),
        "calibration": calibration_metrics(probabilities, targets, calibration_bins),
        "rank_accuracy": {},
        "rank_point_rmse": float(np.sqrt(np.square(expected_points - observed_points).mean())),
        "rank_point_mae": float(np.abs(expected_points - observed_points).mean()),
        "predicted_rank_point_mean": float(expected_points.mean()),
        "observed_rank_point_mean": float(observed_points.mean()),
    }
    for rank in range(4):
        mask = targets == rank
        result["rank_accuracy"][str(rank + 1)] = {
            "samples": int(mask.sum()),
            "accuracy": float((predictions[mask] == targets[mask]).mean()) if mask.any() else None,
            "mean_probability": float(probabilities[mask, rank].mean()) if mask.any() else None,
        }
    result["segments"] = _segments(
        probabilities,
        targets,
        metadata,
        rewards,
        calibration_bins,
        point_difference_bins,
    )
    return result


def calibration_metrics(probabilities: np.ndarray, targets: np.ndarray, bins: int) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    entries: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else None
        mean_confidence = float(confidence[mask].mean()) if count else None
        if count:
            ece += count / len(targets) * abs(float(accuracy) - float(mean_confidence))
        entries.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "samples": count,
                "accuracy": accuracy,
                "confidence": mean_confidence,
            }
        )
    return {"ece": float(ece), "bins": entries}


def _segments(
    probabilities: np.ndarray,
    targets: np.ndarray,
    metadata: dict[str, np.ndarray],
    rewards: list[float],
    calibration_bins: int,
    point_difference_bins: list[int],
) -> dict[str, dict[str, Any]]:
    del calibration_bins  # Segment rows intentionally stay compact.
    round_number = metadata["cumulative_round"].astype(int)
    current_rank = metadata["current_rank"].astype(int)
    dealer = metadata["dealer_relative"].astype(int)
    # Each difference is self minus opponent.  The minimum is therefore the
    # gap to the current leader (positive only when self leads everybody).
    leader_gap = np.min(
        np.stack(
            (metadata["diff_right"], metadata["diff_across"], metadata["diff_left"]),
            axis=1,
        ),
        axis=1,
    )
    boundaries = np.asarray(point_difference_bins, dtype=float)
    if boundaries.ndim != 1 or len(boundaries) < 2 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("point_difference_bins must be strictly increasing")
    difference_labels = np.asarray([_bin_label(value, boundaries) for value in leader_gap], dtype=object)
    groups = {
        "cumulative_round": round_number.astype(str),
        "current_rank": current_rank.astype(str),
        "point_difference": difference_labels,
        "wind": np.where(round_number <= 4, "east", np.where(round_number <= 8, "south", "extra")),
        "dealer": np.where(dealer == 0, "dealer", "non_dealer"),
    }
    return {
        name: _group_metrics(values, probabilities, targets, rewards)
        for name, values in groups.items()
    }


def _bin_label(value: float, boundaries: np.ndarray) -> str:
    if value < boundaries[0]:
        return f"<{boundaries[0]:g}"
    if value >= boundaries[-1]:
        return f">={boundaries[-1]:g}"
    index = int(np.searchsorted(boundaries, value, side="right") - 1)
    return f"[{boundaries[index]:g},{boundaries[index + 1]:g})"


def _group_metrics(
    groups: np.ndarray,
    probabilities: np.ndarray,
    targets: np.ndarray,
    rewards: list[float],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    rewards_array = np.asarray(rewards)
    for value in sorted(set(groups.tolist())):
        mask = groups == value
        probs = probabilities[mask]
        labels = targets[mask]
        rows = np.arange(len(labels))
        predictions = probs.argmax(axis=1)
        predicted_points = probs @ rewards_array
        actual_points = rewards_array[labels]
        result[str(value)] = {
            "samples": int(mask.sum()),
            "cross_entropy": float(-np.log(probs[rows, labels]).mean()),
            "brier_score": float(np.square(probs - np.eye(4)[labels]).sum(axis=1).mean()),
            "accuracy": float((predictions == labels).mean()),
            "rank_point_rmse": float(np.sqrt(np.square(predicted_points - actual_points).mean())),
            "rank_point_mae": float(np.abs(predicted_points - actual_points).mean()),
        }
    return result
