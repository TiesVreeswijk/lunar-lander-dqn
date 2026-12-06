"""Checks for the evaluation protocol: run with `pytest -v` from the project root."""

from pathlib import Path

from src.config import load_config
from src.evaluate import evaluate, make_random_policy, save_results, summarize

CONFIG = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "dqn_lunarlander.yaml"))


def test_uses_fixed_seeds():
    results = evaluate(make_random_policy(4, seed=0), CONFIG, episodes=3)
    start = CONFIG["evaluation"]["seed_start"]
    assert [r["seed"] for r in results] == [start, start + 1, start + 2]


def test_random_baseline_is_reproducible():
    a = evaluate(make_random_policy(4, seed=0), CONFIG, episodes=5)
    b = evaluate(make_random_policy(4, seed=0), CONFIG, episodes=5)
    assert [r["return"] for r in a] == [r["return"] for r in b]


def test_summary_and_files(tmp_path):
    results = evaluate(make_random_policy(4, seed=0), CONFIG, episodes=5)
    summary = summarize(results, solved_score=200)
    assert summary["episodes"] == 5
    assert summary["min"] <= summary["mean"] <= summary["max"]
    csv_path, json_path = save_results(results, summary, tmp_path, "check")
    assert csv_path.exists() and json_path.exists()
    assert len(csv_path.read_text().strip().splitlines()) == 6  # header + 5 episodes
