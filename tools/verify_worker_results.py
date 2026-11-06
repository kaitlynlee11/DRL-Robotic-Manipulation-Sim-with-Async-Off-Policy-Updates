"""Audit complete worker comparisons against raw per-transition/update logs."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddpg.comparison import load_runs


def verify(root):
    runs = load_runs(root)
    targets_by_seed = {}
    for run in runs:
        directory, summary, settings = run["directory"], run["summary"], run["settings"]
        config = json.loads((directory / "config.json").read_text())
        assert len({w["pid"] for w in config["workers"]}) == summary["workers"]
        with (directory / "transitions.csv").open() as file:
            transitions = list(csv.DictReader(file))
        assert len(transitions) == summary["steps"] == summary["reserved_interactions"]
        assert sorted(int(t["ticket"]) for t in transitions) == list(range(summary["steps"]))
        counts = [sum(int(t["worker"]) == i for t in transitions) for i in range(summary["workers"])]
        assert counts == summary["worker_interactions"] and all(counts)
        assert sum(int(t["ticket"]) < settings["warmup"] for t in transitions) == settings["warmup"]
        with (directory / "updates.csv").open() as file:
            updates = list(csv.DictReader(file))
        assert len(updates) == summary["updates"] == summary["steps"] - settings["warmup"]
        losses = np.array([float(row["critic_loss"]) for row in updates])
        assert np.isfinite(losses).all()
        np.testing.assert_allclose(losses[-2000:].mean(), summary["last_2000_mean_critic_loss"])
        streak, crossing = 0, None
        for row in run["history"]:
            streak = streak + 1 if row["success_rate"] >= settings["required_success"] else 0
            if crossing is None and streak >= settings["consecutive_evaluations"]:
                crossing = row["step"]
        assert crossing == (summary["threshold"]["step"] if summary["threshold"] else None)
        test = json.loads((directory / "test_episodes.json").read_text())
        assert len(test) == settings["test_episodes"]
        np.testing.assert_allclose(np.mean([t["success"] for t in test]), summary["held_out_success_rate"])
        targets = [t["target"] for t in test]
        if summary["seed"] in targets_by_seed:
            assert targets == targets_by_seed[summary["seed"]]
        targets_by_seed[summary["seed"]] = targets
    print(f"Verified {len(runs)} runs: exact budgets, unique tickets, all worker contributions, "
          "per-update losses, censored threshold crossings, and matched fresh test targets.")


if __name__ == "__main__":
    verify(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "worker-comparison")
