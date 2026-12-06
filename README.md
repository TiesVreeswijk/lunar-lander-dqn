# Teaching an AI to land on the Moon: DQN on LunarLander

A Deep Q-Network written from scratch in PyTorch that learns to land in Gymnasium's
`LunarLander-v3`. **Goal:** an average of at least 200 points over 100 evaluation episodes
(no exploration, fixed seeds), by 20 January 2027.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest -v
```

## How to run

```powershell
python -m src.train --config configs/dqn_lunarlander.yaml --seed 0
python -m src.evaluate --agent random
python -m src.evaluate --agent dqn --checkpoint models/best.pt
tensorboard --logdir runs
```

## Results

Evaluation protocol: 100 episodes, environment seeds 1000–1099, no exploration
(see `configs/dqn_lunarlander.yaml` and `src/evaluate.py`). Solved = mean ≥ 200.

| Agent  | Mean score | Std   | Min    | Max  | Episodes ≥ 200 | Mean episode length |
|--------|-----------:|------:|-------:|-----:|---------------:|--------------------:|
| Random | **−205.9** | 118.6 | −638.0 | 33.7 | 0 / 100        | 96 steps            |
| DQN    | _TBD_      |       |        |      |                |                     |

The random agent crashes quickly (about 96 steps per episode): it ends roughly 406 points
below the "solved" line. Per-episode scores: `results/random_baseline.csv`.

## Sprint progress

- [x] Sprint 1 (1–13 Dec): setup, random baseline, theory note (`report/theory_note.md`)
- [ ] Sprint 2 (14–20 Dec): DQN with replay buffer, target network, first rising learning curve
- [ ] Sprint 3 (4–13 Jan): tuning, 3 seeds, 200+ on the 100-episode test
- [ ] Sprint 4 (14–20 Jan): final evaluation, videos, report, demo

## Layout

```
configs/   all hyperparameters (dqn_lunarlander.yaml)
src/       network, replay buffer, agent, train, evaluate, record_video
tests/     environment checks, CartPole sanity run
runs/      TensorBoard logs per run
models/    saved checkpoints
results/   charts, tables, videos
report/    final report
```
