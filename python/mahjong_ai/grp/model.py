"""Configurable MLP models and losses for GRP."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from .config import ModelConfig


_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
}


class GRPMLP(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in config.hidden_dims:
            layers.extend((nn.Linear(previous, hidden), _ACTIVATIONS[config.activation]()))
            if config.dropout:
                layers.append(nn.Dropout(config.dropout))
            previous = hidden
        outputs = 4 if config.output_structure == "self_rank" else 16
        layers.append(nn.Linear(previous, outputs))
        self.network = nn.Sequential(*layers)
        self.output_structure = config.output_structure

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.network(features)
        if self.output_structure == "all_players_rank":
            return logits.reshape(-1, 4, 4)
        return logits

    def probabilities(self, features: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self(features), dim=-1)


def grp_loss(logits: torch.Tensor, targets: torch.Tensor, name: str) -> torch.Tensor:
    if name == "cross_entropy":
        return nn.functional.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1))
    if name == "brier":
        one_hot = nn.functional.one_hot(targets, num_classes=4).to(logits.dtype)
        return torch.mean(torch.sum((torch.softmax(logits, dim=-1) - one_hot) ** 2, dim=-1))
    raise ValueError(f"unsupported GRP loss: {name}")
