"""Door training success against aggregate completed episode number."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def rolling_success(successes, window):
    values = np.asarray(successes, dtype=float)
    if window < 1 or len(values) < window:
        raise ValueError("A full positive episode window is required")
    if not np.isin(values, [0, 1]).all():
        raise ValueError("Episode outcomes must be binary")
    return np.clip(np.convolve(values, np.ones(window) / window, mode="valid"), 0, 1)


def plot_episodes(root, window=20):
    root = Path(root)
    groups = {}
    for workers in (1, 2, 4):
        series = []
        for seed in range(30):
            with (root / f"w{workers}-seed{seed}" / "episodes.csv").open() as file:
                episodes = list(csv.DictReader(file))
            steps = [int(row["step"]) for row in episodes]
            if any(a >= b for a, b in zip(steps, steps[1:])):
                raise ValueError("Episodes must be ordered by learner receipt/completion")
            series.append([int(row["success"]) for row in episodes])
        groups[workers] = series
    common = min(len(run) for group in groups.values() for run in group)
    x = np.arange(window, common + 1)
    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    colors = {1: "#2266aa", 2: "#da7c13", 4: "#238b45"}
    rows = []
    for workers, series in groups.items():
        values = np.array([rolling_success(run[:common], window) for run in series])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        ax.plot(x, mean, color=colors[workers], linewidth=2,
                label=f"{workers} worker{'s' if workers > 1 else ''}")
        ax.fill_between(x, np.maximum(0, mean - sd), np.minimum(1, mean + sd),
                        color=colors[workers], alpha=0.13)
        rows.extend(dict(workers=workers, episode=int(episode), seeds=30, window=window,
                         mean_success_rate=float(m), sd_success_rate=float(s))
                    for episode, m, s in zip(x, mean, sd))
    ax.set(xlabel="Completed training episode number (all workers combined)",
           ylabel=f"Training success rate (previous {window} episodes)", ylim=(-0.02, 1.02),
           xlim=(window, common), title="Door pushing: success versus episode number")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.suptitle(f"30 seeds per configuration; bands show +/-1 sample SD\n"
                 f"First {common} episodes shared by all 90 runs; exploration enabled", fontsize=10)
    for extension in ("png", "svg"):
        fig.savefig(root / f"success-vs-episodes.{extension}", dpi=170)
    plt.close(fig)
    with (root / "success-vs-episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(window=window, seeds_per_configuration=30, common_completed_episodes=common,
        episode_counts={w:dict(min=min(map(len, group)), max=max(map(len, group))) for w, group in groups.items()},
        metric="Mean across seeds of rolling training episode success; exploration enabled",
        ordering="Aggregate completion order in episodes.csv; not worker-local episode IDs",
        band="One sample standard deviation across seed-level rolling rates; clipped to [0,1]",
        coverage="Only episode numbers reached by all 90 runs; no padding or survivor-only tails")
    (root / "success-vs-episodes-metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/door-pushing-30-seeds")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(plot_episodes(args.input, args.window), indent=2))
