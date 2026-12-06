"""Environment checks: run with `pytest -v` from the project root."""

import gymnasium as gym
import torch


def test_lunarlander_runs():
    env = gym.make("LunarLander-v3")
    state, _ = env.reset(seed=0)
    assert state.shape == (8,)
    assert env.action_space.n == 4
    for _ in range(50):
        state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            state, _ = env.reset()
    env.close()


def test_cartpole_runs():
    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=0)
    assert state.shape == (4,)
    env.close()


def test_torch_cuda():
    """Fails if PyTorch cannot use the GPU. Training still works on CPU, just slower."""
    assert torch.cuda.is_available(), "CUDA not available: check the cu128 PyTorch build"
    x = torch.randn(256, 8, device="cuda")
    assert (x @ x.T).shape == (256, 256)
