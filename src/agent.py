"""DQN agent: chooses actions, learns from replayed batches, keeps a target network."""

import torch

from src.network import QNetwork


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, config: dict, device: torch.device):
        self.n_actions = n_actions
        self.device = device
        self.config = config
        # TODO (Sprint 2):
        #   - online network and target network (QNetwork), target starts as a copy
        #   - optimizer (e.g. Adam) on the online network
        raise NotImplementedError

    def act(self, state, epsilon: float) -> int:
        """Epsilon-greedy: random action with probability epsilon, else argmax Q."""
        raise NotImplementedError

    def learn(self, batch) -> float:
        """One gradient step on a batch. Returns the loss value for logging.

        Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
        """
        raise NotImplementedError

    def update_target(self) -> None:
        """Copy the online network's weights into the target network."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    def load(self, path: str) -> None:
        raise NotImplementedError
