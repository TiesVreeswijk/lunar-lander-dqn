"""Q-network: maps a state (8 numbers) to one Q-value per action (4 numbers)."""

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_sizes: list[int]):
        super().__init__()
        # TODO (Sprint 2): build a fully connected network
        #   state_dim -> hidden_sizes[0] -> ... -> n_actions, ReLU between layers,
        #   no activation on the output layer (Q-values can be any real number).
        raise NotImplementedError

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: (batch, state_dim) -> Q-values: (batch, n_actions)."""
        raise NotImplementedError
