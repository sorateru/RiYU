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
    reward_systems: dict[str, list[float]] | None = None,
    calibration_bins: int,
    point_difference_bins: list[int],
    bootstrap_replicates: int = 0,
    bootstrap_confidence: float = 0.95,
    bootstrap_seed: int = 20261211,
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
        binary_target = (targets == rank).astype(np.int8)
        reliability = binary_calibration_metrics(
            probabilities[:, rank], binary_target, calibration_bins
        )
        result["rank_accuracy"][str(rank + 1)] = {
            "samples": int(mask.sum()),
            "accuracy": float((predictions[mask] == targets[mask]).mean()) if mask.any() else None,
            "mean_probability": float(probabilities[mask, rank].mean()) if mask.any() else None,
            "brier_score": float(np.square(probabilities[:, rank] - binary_target).mean()),
            "ece": reliability["ece"],
            "reliability": reliability["bins"],
        }
    result["fourth_place_probability"] = {
        "brier_score": result["rank_accuracy"]["4"]["brier_score"],
        "ece": result["rank_accuracy"]["4"]["ece"],
        "reliability": result["rank_accuracy"]["4"]["reliability"],
    }
    systems = {"primary": rewards, **(reward_systems or {})}
    result["reward_systems"] = {
        name: reward_metrics(probabilities, targets, values, calibration_bins)
        for name, values in systems.items()
    }
    if bootstrap_replicates:
        result["bootstrap"] = grouped_bootstrap_confidence_intervals(
            probabilities,
            targets,
            metadata["match_id"],
            rewards,
            replicates=bootstrap_replicates,
            confidence=bootstrap_confidence,
            seed=bootstrap_seed,
        )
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


def binary_calibration_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    bins: int,
) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    entries: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
        else:
            mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
        count = int(mask.sum())
        predicted = float(probabilities[mask].mean()) if count else None
        observed = float(targets[mask].mean()) if count else None
        if count:
            ece += count / len(targets) * abs(float(predicted) - float(observed))
        entries.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "samples": count,
                "predicted_probability": predicted,
                "observed_frequency": observed,
            }
        )
    return {"ece": float(ece), "bins": entries}


def reward_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    rewards: list[float],
    bins: int,
) -> dict[str, Any]:
    values = np.asarray(rewards, dtype=np.float64)
    predicted = probabilities @ values
    observed = values[targets]
    if np.allclose(predicted.min(), predicted.max()):
        edges = np.asarray([predicted.min(), predicted.max() + 1e-9])
    else:
        edges = np.linspace(predicted.min(), predicted.max(), bins + 1)
    reliability: list[dict[str, Any]] = []
    calibration_error = 0.0
    for index in range(len(edges) - 1):
        mask = (predicted >= edges[index]) & (
            predicted <= edges[index + 1] if index == len(edges) - 2 else predicted < edges[index + 1]
        )
        count = int(mask.sum())
        predicted_mean = float(predicted[mask].mean()) if count else None
        observed_mean = float(observed[mask].mean()) if count else None
        if count:
            calibration_error += count / len(targets) * abs(float(predicted_mean) - float(observed_mean))
        reliability.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "samples": count,
                "predicted_mean": predicted_mean,
                "observed_mean": observed_mean,
            }
        )
    return {
        "rewards": list(map(float, rewards)),
        "rmse": float(np.sqrt(np.square(predicted - observed).mean())),
        "mae": float(np.abs(predicted - observed).mean()),
        "calibration_mae": float(calibration_error),
        "reliability": reliability,
    }


def grouped_bootstrap_confidence_intervals(
    probabilities: np.ndarray,
    targets: np.ndarray,
    match_ids: np.ndarray,
    rewards: list[float],
    *,
    replicates: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap complete matches, preserving every round/player row in a match."""

    unique, inverse = np.unique(match_ids, return_inverse=True)
    groups = len(unique)
    one_hot = np.eye(4)[targets]
    reward_values = np.asarray(rewards)
    predicted_reward = probabilities @ reward_values
    observed_reward = reward_values[targets]
    row_metrics = {
        "cross_entropy": -np.log(np.clip(probabilities[np.arange(len(targets)), targets], 1e-12, 1.0)),
        "brier_score": np.square(probabilities - one_hot).sum(axis=1),
        "accuracy": (probabilities.argmax(axis=1) == targets).astype(np.float64),
        "rank_point_squared_error": np.square(predicted_reward - observed_reward),
        "rank_point_absolute_error": np.abs(predicted_reward - observed_reward),
    }
    counts = np.bincount(inverse, minlength=groups).astype(np.float64)
    sums = {
        name: np.bincount(inverse, weights=values, minlength=groups)
        for name, values in row_metrics.items()
    }
    rng = np.random.default_rng(seed)
    samples: dict[str, np.ndarray] = {
        "cross_entropy": np.empty(replicates),
        "brier_score": np.empty(replicates),
        "accuracy": np.empty(replicates),
        "rank_point_rmse": np.empty(replicates),
        "rank_point_mae": np.empty(replicates),
    }
    for replicate in range(replicates):
        chosen = rng.integers(0, groups, size=groups)
        denominator = counts[chosen].sum()
        samples["cross_entropy"][replicate] = sums["cross_entropy"][chosen].sum() / denominator
        samples["brier_score"][replicate] = sums["brier_score"][chosen].sum() / denominator
        samples["accuracy"][replicate] = sums["accuracy"][chosen].sum() / denominator
        samples["rank_point_rmse"][replicate] = np.sqrt(
            sums["rank_point_squared_error"][chosen].sum() / denominator
        )
        samples["rank_point_mae"][replicate] = (
            sums["rank_point_absolute_error"][chosen].sum() / denominator
        )
    alpha = (1.0 - confidence) / 2.0
    result: dict[str, Any] = {
        "unit": "match",
        "matches": groups,
        "replicates": replicates,
        "confidence": confidence,
    }
    result.update(
        {
            name: {
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
            "bootstrap_mean": float(values.mean()),
        }
        for name, values in samples.items()
        }
    )
    return result


def paired_bootstrap_difference(
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    targets: np.ndarray,
    match_ids: np.ndarray,
    *,
    replicates: int = 2000,
    confidence: float = 0.95,
    seed: int = 20261211,
) -> dict[str, Any]:
    if probabilities_a.shape != probabilities_b.shape:
        raise ValueError("paired predictions must have identical shapes")
    unique, inverse = np.unique(match_ids, return_inverse=True)
    groups = len(unique)
    one_hot = np.eye(4)[targets]
    row_differences = {
        "cross_entropy_a_minus_b": -np.log(np.clip(probabilities_a[np.arange(len(targets)), targets], 1e-12, 1.0))
        + np.log(np.clip(probabilities_b[np.arange(len(targets)), targets], 1e-12, 1.0)),
        "brier_a_minus_b": np.square(probabilities_a - one_hot).sum(axis=1)
        - np.square(probabilities_b - one_hot).sum(axis=1),
    }
    counts = np.bincount(inverse, minlength=groups).astype(np.float64)
    sums = {name: np.bincount(inverse, weights=value, minlength=groups) for name, value in row_differences.items()}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(replicates) for name in row_differences}
    for replicate in range(replicates):
        chosen = rng.integers(0, groups, size=groups)
        denominator = counts[chosen].sum()
        for name in draws:
            draws[name][replicate] = sums[name][chosen].sum() / denominator
    alpha = (1.0 - confidence) / 2.0
    result: dict[str, Any] = {
        "unit": "match",
        "matches": groups,
        "replicates": replicates,
    }
    result.update(
        {
            name: {
            "mean": float(values.mean()),
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
        }
        for name, values in draws.items()
        }
    )
    return result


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
