"""Training loop with TensorBoard logging.

Run from the project root:  python -m src.train --config configs/dqn_lunarlander.yaml --seed 0
"""

import argparse

from src.config import load_config


def train(config: dict, seed: int) -> None:
    # TODO (Sprint 2):
    #   1. make the env, set seeds (python, numpy, torch, env.reset(seed=...))
    #   2. create agent + replay buffer, SummaryWriter in runs/<name>_seed<seed>
    #   3. loop over episodes: act with decaying epsilon, store transitions,
    #      learn every `train_every` steps, sync target every `target_update_every`
    #   4. log episode return, 100-episode moving average, loss, epsilon
    #   5. save the best checkpoint (by moving average), not just the last one
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dqn_lunarlander.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config["env"]["seed"]
    train(config, seed)


if __name__ == "__main__":
    main()
