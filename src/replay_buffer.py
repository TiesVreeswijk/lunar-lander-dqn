"""Experience replay: stores transitions and samples random mini-batches."""

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, seed: int | None = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        # TODO (Sprint 2): pre-allocate numpy arrays for states, actions, rewards,
        #   next_states and dones; keep a write index and the current size.
        raise NotImplementedError

    def add(self, state, action: int, reward: float, next_state, done: bool) -> None:
        """Store one transition, overwriting the oldest when full."""
        raise NotImplementedError

    def sample(self, batch_size: int):
        """Return a random batch: (states, actions, rewards, next_states, dones)."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
