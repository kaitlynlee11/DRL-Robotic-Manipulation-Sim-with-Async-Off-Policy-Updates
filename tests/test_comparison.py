import json

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ddpg.comparison import aggregate, load_runs


def test_completed_budget_threshold_censoring_and_seed_weighting():
    # Two groups can have identical crossing times among successes, but a
    # different number of censored runs. Never turn missing times into zero.
    fields = ["average_training_episodic_reward", "training_success_rate", "final_evaluation_return",
              "final_evaluation_success_rate", "held_out_mean_return", "held_out_success_rate",
              "training_wall_seconds", "total_wall_seconds", "startup_seconds", "optimization_seconds",
              "queue_wait_seconds", "monitoring_evaluation_seconds", "interactions_per_second",
              "last_2000_mean_critic_loss", "mean_policy_lag"]
    runs = []
    for workers in (1, 2):
        for seed in range(3):
            summary = {key: (seed + 1) / 5 for key in fields}
            summary.update(workers=workers, seed=seed,
                threshold={"step": 10_000, "wall_seconds": 30} if seed < workers else None)
            runs.append({"summary": summary})
    groups = aggregate(runs)
    assert groups[1]["reached"] == 1 and groups[2]["reached"] == 2
    assert groups[1]["threshold_steps"] == {"mean": 10_000, "std": 0, "n": 1}
    assert groups[2]["threshold_steps"] == {"mean": 10_000, "std": 0, "n": 2}
    assert np.isclose(groups[1]["metrics"]["held_out_success_rate"]["mean"], 0.4)
    assert np.isclose(groups[1]["metrics"]["held_out_success_rate"]["std"], 0.2)


def test_loader_rejects_unmatched_budgets(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [
        {"workers": 1, "seed": 0, "steps": 20_000, "warmup": 1000}]}))
    directory = tmp_path / "w1-seed0"
    directory.mkdir()
    (directory / "summary.json").write_text(json.dumps({"steps": 20_000, "updates": 18_999}))
    with pytest.raises(ValueError, match="budget"):
        load_runs(tmp_path)
