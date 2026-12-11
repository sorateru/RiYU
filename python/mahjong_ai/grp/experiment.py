"""Train, resume, evaluate, and persist reproducible GRP experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import ExperimentConfig
from .data import GRPDataModule
from .metrics import evaluate_probabilities
from .model import GRPMLP, grp_loss


def run_experiment(config: ExperimentConfig, *, resume: bool = False) -> dict[str, Any]:
    config.validate()
    _seed_everything(config.training.seed)
    output = Path(config.output_root) / config.experiment_id
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"experiment output already exists; use --resume: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    device = _select_device(config.training.device)
    data = GRPDataModule(config)
    train_x, train_y, _train_meta = data.split_arrays("train")
    validation_x, validation_y, validation_meta = data.split_arrays("validation")
    test_x, test_y, test_meta = data.split_arrays("test")
    model = GRPMLP(train_x.shape[1], config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    train_loader = _loader(train_x, train_y, config, shuffle=True)
    validation_loader = _loader(validation_x, validation_y, config, shuffle=False)
    test_loader = _loader(test_x, test_y, config, shuffle=False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    start_epoch = 1
    best_epoch = 0
    best_validation = float("inf")
    stale_epochs = 0
    total_training_seconds = 0.0
    history_path = output / "epochs.jsonl"
    last_checkpoint = output / "checkpoint-last.pt"
    best_checkpoint = output / "model-best.pt"
    if resume and last_checkpoint.exists():
        state = torch.load(last_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best_epoch = int(state["best_epoch"])
        best_validation = float(state["best_validation"])
        stale_epochs = int(state["stale_epochs"])
        total_training_seconds = float(state.get("total_training_seconds", 0.0))

    started = time.perf_counter()
    stopped_early = False
    with history_path.open("a" if resume else "w", encoding="utf-8") as history:
        for epoch in range(start_epoch, config.training.epochs + 1):
            epoch_started = time.perf_counter()
            train_loss = _train_epoch(model, train_loader, optimizer, device, config.training.loss)
            validation_loss, validation_probabilities = _predict(
                model, validation_loader, device, config.training.loss
            )
            validation_metrics = evaluate_probabilities(
                validation_probabilities,
                validation_y,
                validation_meta,
                rewards=config.evaluation.rewards,
                calibration_bins=config.evaluation.calibration_bins,
                point_difference_bins=config.evaluation.point_difference_bins,
            )
            elapsed = time.perf_counter() - epoch_started
            total_training_seconds += elapsed
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_cross_entropy": validation_metrics["cross_entropy"],
                "validation_brier_score": validation_metrics["brier_score"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_ece": validation_metrics["calibration"]["ece"],
                "epoch_seconds": elapsed,
            }
            history.write(json.dumps(record, sort_keys=True) + "\n")
            history.flush()
            improved = validation_loss < best_validation - config.training.early_stopping_min_delta
            if improved:
                best_validation = validation_loss
                best_epoch = epoch
                stale_epochs = 0
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "config": config.to_dict()},
                    best_checkpoint,
                )
            else:
                stale_epochs += 1
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_validation": best_validation,
                "stale_epochs": stale_epochs,
                "total_training_seconds": total_training_seconds,
                "config": config.to_dict(),
            }
            if epoch % config.training.checkpoint_every == 0 or epoch == config.training.epochs:
                torch.save(state, last_checkpoint)
            if config.training.early_stopping and stale_epochs >= config.training.early_stopping_patience:
                stopped_early = True
                break

    wall_training_seconds = time.perf_counter() - started
    if not best_checkpoint.exists():
        raise RuntimeError("training did not produce a best checkpoint")
    best_state = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    validation_loss, validation_probabilities, validation_inference = _timed_predict(
        model, validation_loader, device, config.training.loss
    )
    test_loss, test_probabilities, test_inference = _timed_predict(
        model, test_loader, device, config.training.loss
    )
    validation_metrics = evaluate_probabilities(
        validation_probabilities,
        validation_y,
        validation_meta,
        rewards=config.evaluation.rewards,
        calibration_bins=config.evaluation.calibration_bins,
        point_difference_bins=config.evaluation.point_difference_bins,
    )
    test_metrics = evaluate_probabilities(
        test_probabilities,
        test_y,
        test_meta,
        rewards=config.evaluation.rewards,
        calibration_bins=config.evaluation.calibration_bins,
        point_difference_bins=config.evaluation.point_difference_bins,
    )
    validation_metrics["configured_loss"] = validation_loss
    test_metrics["configured_loss"] = test_loss
    validation_metrics["inference_seconds"] = validation_inference
    test_metrics["inference_seconds"] = test_inference
    validation_metrics["inference_microseconds_per_sample"] = validation_inference * 1e6 / len(validation_y)
    test_metrics["inference_microseconds_per_sample"] = test_inference * 1e6 / len(test_y)

    result = {
        "experiment_id": config.experiment_id,
        "status": "complete",
        "config": config.to_dict(),
        "data": data.dataset_info(),
        "training": {
            "best_epoch": best_epoch,
            "stopped_early": stopped_early,
            "training_seconds": total_training_seconds,
            "wall_training_seconds": wall_training_seconds,
            "parameter_count": parameter_count,
            "peak_process_memory_bytes": _peak_process_memory_bytes(),
            "peak_mps_memory_bytes": _peak_mps_memory_bytes() if device.type == "mps" else None,
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "environment": _environment(device),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "source_fingerprints": _source_fingerprints(),
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "result.md").write_text(_result_markdown(result), encoding="utf-8")
    return result


def _loader(features: np.ndarray, labels: np.ndarray, config: ExperimentConfig, *, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    generator = torch.Generator().manual_seed(config.training.seed)
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=config.training.num_workers,
        generator=generator,
    )


def _train_epoch(
    model: GRPMLP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_name: str,
) -> float:
    model.train()
    total = 0.0
    samples = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = grp_loss(model(features), targets, loss_name)
        loss.backward()
        optimizer.step()
        batch = features.shape[0]
        total += float(loss.detach()) * batch
        samples += batch
    return total / samples


@torch.inference_mode()
def _predict(
    model: GRPMLP,
    loader: DataLoader,
    device: torch.device,
    loss_name: str,
) -> tuple[float, np.ndarray]:
    model.eval()
    total = 0.0
    samples = 0
    chunks: list[np.ndarray] = []
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        logits = model(features)
        loss = grp_loss(logits, targets, loss_name)
        probabilities = torch.softmax(logits, dim=-1)
        batch = features.shape[0]
        total += float(loss) * batch
        samples += batch
        chunks.append(probabilities.cpu().numpy())
    return total / samples, np.concatenate(chunks, axis=0)


def _timed_predict(
    model: GRPMLP,
    loader: DataLoader,
    device: torch.device,
    loss_name: str,
) -> tuple[float, np.ndarray, float]:
    _synchronize(device)
    started = time.perf_counter()
    loss, probabilities = _predict(model, loader, device, loss_name)
    _synchronize(device)
    return loss, probabilities, time.perf_counter() - started


def _select_device(requested: str) -> torch.device:
    available = bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    if requested == "mps" and not available:
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false")
    if requested == "mps" or (requested == "auto" and available):
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if hasattr(torch.mps, "reset_peak_memory_stats"):
            torch.mps.reset_peak_memory_stats()
        return torch.device("mps")
    return torch.device("cpu")


def _synchronize(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _peak_process_memory_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _peak_mps_memory_bytes() -> int | None:
    if hasattr(torch.mps, "driver_allocated_memory"):
        return int(torch.mps.driver_allocated_memory())
    return None


def _environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cpu_count": os.cpu_count(),
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    try:
        return bool(
            subprocess.run(
                ["git", "status", "--short"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_fingerprints() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    paths = [
        *sorted((root / "python/mahjong_ai/grp").glob("*.py")),
        root / "tools/build_grp_dataset.py",
        root / "tools/run_grp_experiment.py",
        root / "tools/run_grp_ablation.py",
    ]
    result: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            result[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _result_markdown(result: dict[str, Any]) -> str:
    test = result["test"]
    training = result["training"]
    return f"""# GRP experiment: {result['experiment_id']}

| Metric | Value |
|---|---:|
| Cross Entropy | {test['cross_entropy']:.6f} |
| Brier Score | {test['brier_score']:.6f} |
| Calibration ECE | {test['calibration']['ece']:.6f} |
| Accuracy | {test['accuracy']:.6f} |
| Rank-point RMSE | {test['rank_point_rmse']:.6f} |
| Rank-point MAE | {test['rank_point_mae']:.6f} |
| Training seconds | {training['training_seconds']:.3f} |
| Test inference seconds | {test['inference_seconds']:.6f} |
| Parameters | {training['parameter_count']} |
| Peak process memory (bytes) | {training['peak_process_memory_bytes']} |

Best epoch: {training['best_epoch']}. Device: {result['environment']['device']}.

The complete configuration, per-rank metrics, calibration bins, and segmented metrics are in `result.json`.
"""
