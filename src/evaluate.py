"""Fixed evaluation protocol: 100 episodes, fixed seeds, no exploration.

The same protocol is used for the random baseline and for the trained DQN, so the
numbers can be compared directly.

Run from the project root:
    python -m src.evaluate --agent random
    python -m src.evaluate --agent dqn --checkpoint models/best.pt
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np

from src.config import load_config

Policy = Callable[[np.ndarray], int]


def make_random_policy(n_actions: int, seed: int) -> Policy:
    """A policy that ignores the state and picks a uniformly random action.

    It has its own seeded random generator so the baseline is reproducible.
    """
    rng = np.random.default_rng(seed)

    def policy(state: np.ndarray) -> int:
        return int(rng.integers(n_actions))

    return policy


def run_episode(env: gym.Env, policy: Policy, seed: int) -> tuple[float, int]:
    """Play one episode from env.reset(seed=seed). Returns (total reward, number of steps)."""
    state, _ = env.reset(seed=seed)
    total_reward, steps = 0.0, 0
    done = False
    while not done:
        action = policy(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        steps += 1
        done = terminated or truncated
    return total_reward, steps


def evaluate(policy: Policy, config: dict, episodes: int | None = None) -> list[dict]:
    """Run the fixed test. Episode i uses seed seed_start + i.

    Returns one dict per episode: {"episode", "seed", "return", "steps"}.
    """
    eval_cfg = config["evaluation"]
    episodes = episodes if episodes is not None else eval_cfg["episodes"]
    env = gym.make(config["env"]["id"])
    results = []
    try:
        for i in range(episodes):
            seed = eval_cfg["seed_start"] + i
            ret, steps = run_episode(env, policy, seed)
            results.append({"episode": i, "seed": seed, "return": ret, "steps": steps})
    finally:
        env.close()
    return results


def summarize(results: list[dict], solved_score: float) -> dict:
    returns = np.array([r["return"] for r in results])
    return {
        "episodes": len(returns),
        "mean": float(returns.mean()),
        "std": float(returns.std()),
        "min": float(returns.min()),
        "max": float(returns.max()),
        "median": float(np.median(returns)),
        "episodes_at_or_above_solved": int((returns >= solved_score).sum()),
        "solved": bool(returns.mean() >= solved_score),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
    }


def save_results(results: list[dict], summary: dict, out_dir: Path, name: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    json_path = out_dir / f"{name}.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "seed", "return", "steps"])
        writer.writeheader()
        writer.writerows(results)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return csv_path, json_path


def build_policy(agent: str, config: dict, checkpoint: str | None) -> Policy:
    env = gym.make(config["env"]["id"])
    n_actions = env.action_space.n
    state_dim = env.observation_space.shape[0]
    env.close()

    if agent == "random":
        return make_random_policy(n_actions, seed=config["evaluation"]["seed_start"])

    # Trained DQN: greedy actions only (epsilon = 0), no exploration during the test.
    import torch

    from src.agent import DQNAgent

    if checkpoint is None:
        raise SystemExit("--checkpoint is required for --agent dqn")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dqn = DQNAgent(state_dim, n_actions, config, device)
    dqn.load(checkpoint)
    return lambda state: dqn.act(state, epsilon=0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/dqn_lunarlander.yaml")
    parser.add_argument("--agent", choices=["random", "dqn"], default="random")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--episodes", type=int, default=None, help="override the number of episodes (for quick checks)")
    parser.add_argument("--name", default=None, help="output file name in results/ (default: <agent>_baseline / dqn_eval)")
    args = parser.parse_args()

    config = load_config(args.config)
    policy = build_policy(args.agent, config, args.checkpoint)
    results = evaluate(policy, config, episodes=args.episodes)
    summary = summarize(results, config["evaluation"]["solved_score"])

    name = args.name or ("random_baseline" if args.agent == "random" else "dqn_eval")
    csv_path, json_path = save_results(results, summary, Path(config["logging"]["results_dir"]), name)

    print(f"Agent: {args.agent}   episodes: {summary['episodes']}")
    print(f"Mean score: {summary['mean']:.1f} +/- {summary['std']:.1f}  (min {summary['min']:.1f}, max {summary['max']:.1f})")
    print(f"Episodes >= {config['evaluation']['solved_score']}: {summary['episodes_at_or_above_solved']}")
    print(f"Solved (mean >= {config['evaluation']['solved_score']}): {summary['solved']}")
    print(f"Saved: {csv_path}, {json_path}")


if __name__ == "__main__":
    main()
