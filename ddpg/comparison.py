"""Aggregate saved worker experiments and generate figures and a measured report."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def numeric_csv(path):
    with Path(path).open() as file:
        return [{key: float(value) if value else float("nan") for key, value in row.items()}
                for row in csv.DictReader(file)]


def load_runs(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    runs = []
    for spec in manifest["runs"]:
        directory = root / f"w{spec['workers']}-seed{spec['seed']}"
        summary = json.loads((directory / "summary.json").read_text())
        expected_updates = max(0, spec["steps"] - max(spec["warmup"], 127))  # fixed minibatch size 128
        if summary["steps"] != spec["steps"] or summary["updates"] != expected_updates:
            raise ValueError(f"Unmatched training budget in {directory}")
        runs.append(dict(summary=summary, settings=spec, directory=directory,
                         history=numeric_csv(directory / "evaluation.csv")))
    return runs


def stats(values):
    values = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    return dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                n=len(values)) if len(values) else None


def aggregate(runs):
    groups = {}
    fields = ["average_training_episodic_reward", "training_success_rate", "final_evaluation_return",
              "final_evaluation_success_rate", "held_out_mean_return", "held_out_success_rate",
              "training_wall_seconds", "total_wall_seconds", "startup_seconds", "optimization_seconds",
              "queue_wait_seconds", "monitoring_evaluation_seconds", "interactions_per_second",
              "last_2000_mean_critic_loss", "mean_policy_lag"]
    for workers in sorted({run["summary"]["workers"] for run in runs}):
        summaries = [run["summary"] for run in runs if run["summary"]["workers"] == workers]
        reached = [row["threshold"] for row in summaries if row["threshold"]]
        groups[workers] = dict(workers=workers, seeds=len(summaries), reached=len(reached),
            metrics={key: stats([row[key] for row in summaries]) for key in fields},
            threshold_steps=stats([r["step"] for r in reached]),
            threshold_wall_seconds=stats([r["wall_seconds"] for r in reached]))
    return groups


def comparison_figure(runs, x_axis="step"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = [("mean_return", "Mean noise-free episodic reward"),
               ("success_rate", "Noise-free success fraction"),
               ("training_mean_return", "Training episodic reward (interval mean)"),
               ("mean_critic_loss", "Critic MSE (interval mean)")]
    colors = {1: "#2266aa", 2: "#da7c13", 4: "#238b45"}
    for ax, (metric, label) in zip(axes.flat, metrics):
        for workers in sorted({r["summary"]["workers"] for r in runs}):
            selected = [r for r in runs if r["summary"]["workers"] == workers]
            valid = []
            for run in selected:
                rows = [row for row in run["history"] if np.isfinite(row[metric])]
                if not rows:
                    continue
                x, y = np.array([r[x_axis] for r in rows]), np.array([r[metric] for r in rows])
                valid.append((x, y))
                ax.plot(x, y, color=colors[workers], alpha=0.18, lw=0.8)
            if not valid:
                continue
            # Time curves use only the shared observed time range, never extrapolate.
            lower, upper = max(x[0] for x, _ in valid), min(x[-1] for x, _ in valid)
            grid = np.linspace(lower, upper, 100) if x_axis == "wall_seconds" else valid[0][0]
            values = np.array([np.interp(grid, x, y) for x, y in valid])
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
            ax.plot(grid, mean, color=colors[workers], lw=2, label=f"{workers} worker{'s' if workers > 1 else ''}")
            low, high = mean - std, mean + std
            if metric == "success_rate":
                low, high = np.maximum(low, 0), np.minimum(high, 1)
            ax.fill_between(grid, low, high, color=colors[workers], alpha=0.12,
                            where=low > 0 if metric == "mean_critic_loss" else None)
        ax.set_xlabel("Aggregate training interactions" if x_axis == "step" else "Elapsed wall time (seconds)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.legend()
        if metric == "success_rate":
            ax.axhline(0.9, color="gray", ls="--", lw=0.8)
            ax.set_ylim(0, 1.03)
        if metric == "mean_critic_loss":
            ax.set_yscale("log")
    return fig


def format_stat(value, percent=False, digits=2):
    if value is None:
        return "not reached"
    scale = 100 if percent else 1
    suffix = "%" if percent else ""
    return f"{value['mean'] * scale:.{digits}f} +/- {value['std'] * scale:.{digits}f}{suffix}"


def write_report(root, report):
    root, report = Path(root), Path(report)
    runs = load_runs(root)
    groups = aggregate(runs)
    (root / "aggregate.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    summary_fields = ["workers", "seed", "steps", "updates", "average_training_episodic_reward", "training_success_rate",
                      "final_evaluation_return", "final_evaluation_success_rate", "held_out_mean_return",
                      "held_out_success_rate", "training_wall_seconds", "total_wall_seconds", "startup_seconds",
                      "last_2000_mean_critic_loss", "mean_policy_lag", "threshold_steps", "threshold_wall_seconds"]
    with (root / "run-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        for run in runs:
            row = run["summary"]
            writer.writerow({**{k: row[k] for k in summary_fields if not k.startswith("threshold_")},
                             "threshold_steps": row["threshold"]["step"] if row["threshold"] else None,
                             "threshold_wall_seconds": row["threshold"]["wall_seconds"] if row["threshold"] else None})
    for x_axis, filename in [("step", "learning-by-interactions.png"), ("wall_seconds", "learning-by-time.png")]:
        figure = comparison_figure(runs, x_axis)
        figure.savefig(root / filename, dpi=150)
        plt.close(figure)
    first = runs[0]
    config = json.loads((first["directory"] / "config.json").read_text())
    spec = first["settings"]
    # A relative path remains useful when the repository is copied elsewhere.
    import os
    relative = Path(os.path.relpath(root, report.parent)).as_posix()
    lines = ["# Measured comparison: 1, 2, and 4 asynchronous DDPG workers", "",
        "## Experiment and architecture", "",
        f"This report summarizes {len(runs)} actual runs: {len(runs) // len(groups)} training seeds per worker count, "
        f"each with **{spec['steps']:,} aggregate environment interactions**. All runs use the same new "
        "centralized-learner implementation, including the 1-worker reference. Earlier synchronous "
        "notebook runs stopped at a success threshold and are excluded from this comparison.", "",
        "Each collector is an independent spawned process with its own MuJoCo environment, random stream, "
        "and inference-only actor. Collectors send transitions to a bounded queue. A single centralized learner "
        "inserts all received transitions into one replay buffer and owns the shared actor, critic, optimizers, "
        "and target networks. Workers copy a versioned shared-memory actor snapshot under a lock. "
        "Replay is logically shared by all collectors but physically owned by the learner; workers never write "
        "its NumPy arrays concurrently. Collection proceeds independently of optimization, without a "
        "per-step vector-environment barrier.", "",
        f"Snapshots are published every {spec['publish_every']} learner updates and refreshed at the start of each "
        f"{spec['chunk_size']}-transition collector chunk. The aggregate transition queue holds eight chunks "
        "for every worker count. Additional workers can still add in-flight chunks. Atomic global ticket "
        "reservations limit the entire run to the exact interaction budget; all reserved actions are ingested "
        "before completion. Transitions arrive in scheduling-dependent order. A final next observation is "
        "stored before resetting, and only true terminations disable bootstrapping.", "",
        "## Controlled settings and measurements", "",
        "The task is the existing simplified **random 3D Cartesian reaching** environment, not the paper's "
        "articulated robot or the original planar Reacher. Targets are uniformly sampled between "
        "[0.12, -0.05, 0.15] and [0.40, 0.32, 0.42] m. Success requires remaining within 2.5 cm "
        "for five consecutive 0.04 s control steps. Episodes end on success or truncate at 100 steps. "
        "The reward penalizes distance and control effort and adds a success bonus.", "",
        f"Fixed settings: two 128-unit ReLU layers per network, Adam learning rates 0.001, gamma 0.98, "
        f"tau 0.005, replay capacity 100,000, batch size 128, {spec['warmup']:,} total random warmup actions, "
        f"then **one learner update per accepted interaction after warmup**. Every run performs "
        f"{spec['steps'] - spec['warmup']:,} updates. Gaussian exploration decays according to the global "
        "interaction ticket, not separately per worker. Network/replay initialization uses the training seed; "
        "collector seeds are seed + 1,000,003 * worker ID.", "",
        f"Evaluation uses {spec['eval_episodes']} fixed targets every {spec['eval_every']:,} accepted interactions, "
        f"without exploration or replay insertion. For each training seed, these evaluation targets are identical "
        f"across worker counts. **Target criterion: at least {spec['required_success']:.0%} success on "
        f"{spec['consecutive_evaluations']} consecutive evaluations.** Training continues to the full common "
        f"budget after crossing the criterion. Final policies are also tested on {spec['test_episodes']} "
        "fresh targets per training seed. Monitoring targets start at seed 10,000 + 1,000 * training seed; "
        "test targets start at 100,000 + 1,000 * training seed.", "",
        "Training rewards include exploration and are averaged over completed episodes. Interval means "
        "cover episodes ending since the preceding evaluation; unfinished episodes are excluded. Evaluation "
        "return/success are measured on noise-free episodes. Critic loss is Bellman-target minibatch MSE, "
        "logged **at every learner update**; plotted values average updates within each evaluation interval. "
        "The reported final loss averages the last 2,000 updates.", "",
        "**Wall time** starts on entering the training function and includes model setup, worker startup, "
        "collection, learning, monitoring evaluation, logging/checkpoint I/O, and worker shutdown. "
        "Fresh-target testing is excluded from training wall time and included in the separate total run time. "
        "Threshold time is recorded after the confirming monitoring evaluation. Collectors can fill the "
        "bounded queue while the learner evaluates. Throughput uses the full training wall time. "
        "Runs execute sequentially, rotating worker-count order across seeds to reduce order effects.", "",
        f"Measured on Windows/Python {config['python']}, {config['processor']}, {config['cpu_count']} logical CPUs; "
        f"PyTorch {config['torch']}, Gymnasium {config['gymnasium']}, MuJoCo {config['mujoco']}. "
        "All models run on CPU with one PyTorch thread per process. Timings exclude interpreter/module "
        "import before the training call. No artificial simulation delay is added.", "",
        "## Learning performance", "",
        "Values are **mean +/- sample standard deviation across training seeds**, giving each seed equal "
        "weight. They are descriptive summaries, not confidence intervals.", "",
        "| Workers | Training episode reward, whole run | Final evaluation reward | Final evaluation success | Fresh-target success |",
        "|---:|---:|---:|---:|---:|"]
    for workers, group in groups.items():
        m = group["metrics"]
        lines.append(f"| {workers} | {format_stat(m['average_training_episodic_reward'])} | "
                     f"{format_stat(m['final_evaluation_return'])} | {format_stat(m['final_evaluation_success_rate'], True, 1)} | "
                     f"{format_stat(m['held_out_success_rate'], True, 1)} |")
    lines += ["", "## Sample efficiency and elapsed time", "",
        "A missing threshold is **right-censored at the budget**, not assigned zero or assumed to occur at "
        "the final step. Threshold means below are conditional on successful runs and must be interpreted "
        "alongside the reached count. Crossings are only observed on the evaluation grid.", "",
        "| Workers | Runs reaching criterion | Interactions to criterion, reached runs only | Wall seconds to criterion, reached runs only | Full-budget training seconds | Throughput, interactions/s |",
        "|---:|---:|---:|---:|---:|---:|"]
    for workers, group in groups.items():
        lines.append(f"| {workers} | {group['reached']}/{group['seeds']} | {format_stat(group['threshold_steps'], digits=0)} | "
                     f"{format_stat(group['threshold_wall_seconds'])} | {format_stat(group['metrics']['training_wall_seconds'])} | "
                     f"{format_stat(group['metrics']['interactions_per_second'], digits=1)} |")
    lines += ["", "## Critic loss and runtime diagnostics", "",
        "| Workers | Final 2,000-update critic MSE | Average policy lag, learner updates | Startup seconds | Optimization seconds | Learner queue-wait seconds | Total run seconds, including fresh test |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for workers, group in groups.items():
        m = group["metrics"]
        lines.append(f"| {workers} | {format_stat(m['last_2000_mean_critic_loss'], digits=4)} | "
                     f"{format_stat(m['mean_policy_lag'], digits=1)} | {format_stat(m['startup_seconds'])} | "
                     f"{format_stat(m['optimization_seconds'])} | {format_stat(m['queue_wait_seconds'])} | "
                     f"{format_stat(m['total_wall_seconds'])} |")
    lines += ["", "Policy lag is learner update count at replay insertion minus the actor snapshot version "
        "used for collection. It includes snapshot age, collection and queue delay; it is not gradient "
        "staleness, since there is only one optimizer. Lag summaries include warmup transitions, whose "
        "snapshot version is logged even though their actions are random. Queue wait is time the learner spends requesting "
        "transition chunks, not the time collectors spend blocked on a full queue. Per-transition queue "
        "delay and per-worker contribution counts are also saved.", "",
        "## Learning curves", "",
        f"![Reward, success and critic loss versus interactions]({relative}/learning-by-interactions.png)", "",
        f"![Reward, success and critic loss versus elapsed time]({relative}/learning-by-time.png)", "",
        "Thin lines show seeds; thick lines show means; bands show one sample standard deviation. "
        "For wall-time plots, each group's mean uses linear interpolation only over the time range "
        "observed in every seed; individual lines show their complete ranges. The critic axis is logarithmic.", "",
        "## Interpretation", ""]
    baseline = groups[1]["metrics"]
    for workers in (2, 4):
        m = groups[workers]["metrics"]
        speedup = baseline["training_wall_seconds"]["mean"] / m["training_wall_seconds"]["mean"]
        delta = 100 * (m["held_out_success_rate"]["mean"] - baseline["held_out_success_rate"]["mean"])
        lines.append(f"- **{workers} workers versus 1:** full-budget wall-time speedup is {speedup:.2f}x "
                     f"(baseline mean time divided by this group's mean time); fresh-target success changes "
                     f"by {delta:+.1f} percentage points. {groups[workers]['reached']}/{groups[workers]['seeds']} "
                     f"runs reach the monitoring criterion, compared with {groups[1]['reached']}/{groups[1]['seeds']} "
                     "for the 1-worker reference.")
    best = max(groups, key=lambda w: groups[w]["metrics"]["held_out_success_rate"]["mean"])
    optimization_share = np.mean([r["summary"]["optimization_seconds"] / r["summary"]["training_wall_seconds"]
                                  for r in runs])
    lines += ["", f"At the common interaction budget, **{best} workers have the highest measured mean "
        f"fresh-target success** ({groups[best]['metrics']['held_out_success_rate']['mean']:.1%}). "
        f"Across runs, optimization consumes about **{optimization_share:.0%} of training wall time**. "
        "This supports limited runtime scaling here: the central optimizer dominates and the learner "
        "already rarely waits for more experience. It does not establish that this worker count will "
        "remain best with additional seeds, a longer budget, or different snapshot/queue settings."]
    lines += ["", "Sample efficiency must be judged against aggregate interactions and all threshold outcomes, "
        "rather than collector count or a single best seed. More collectors change experience diversity, "
        "ordering and actor age even with a fixed update ratio. An increase in throughput therefore need "
        "not improve return per interaction or final success. Since the 1-worker reference already overlaps "
        "collection with learning, extra collectors mainly help when one collector cannot keep the learner fed.", "",
        "The runtime diagnostics and very cheap environment make learner optimization, process startup, "
        "serialization, and actor lag plausible limits on scaling. This is an interpretation of the measured "
        "timings, not a controlled causal decomposition. A low queue-wait time is consistent with a learner "
        "that usually has experience available. Critic loss is not a direct task-performance metric: replay "
        "composition, bootstrapped targets and the learned policy all change, so a smaller loss does not "
        "necessarily imply a better policy.", "",
        f"Limitations: only {len(runs) // len(groups)} seeds per group, a {spec['steps']:,}-interaction budget, "
        "small fixed monitoring target sets, and one machine. Scheduling makes asynchronous runs "
        "nondeterministic even with fixed seeds. The monitoring criterion does not establish the same "
        "success rate on fresh targets. These results do not demonstrate a statistically reliable ordering "
        "of worker counts or predict scaling for physical robots, expensive environments, or a GPU learner. "
        "The reward and early success termination also make episode return sensitive to episode length.", "",
        "## Per-seed outcomes", "",
        "| Workers | Seed | Final evaluation reward | Fresh success | Criterion interactions | Full-budget training seconds | Final critic MSE |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for run in sorted(runs, key=lambda r: (r["summary"]["workers"], r["summary"]["seed"])):
        row = run["summary"]
        threshold = f"{row['threshold']['step']:,}" if row["threshold"] else f"> {row['steps']:,} (censored)"
        lines.append(f"| {row['workers']} | {row['seed']} | {row['final_evaluation_return']:.2f} | "
                     f"{row['held_out_success_rate']:.0%} | {threshold} | {row['training_wall_seconds']:.2f} | "
                     f"{row['last_2000_mean_critic_loss']:.4f} |")
    lines += ["", "## Reproduction and evidence", "", "```powershell",
        f".\\.venv\\Scripts\\python.exe -m ddpg.benchmark --output results/worker-comparison-new --steps {spec['steps']} --seeds "
        + " ".join(str(seed) for seed in sorted({r['summary']['seed'] for r in runs})),
        ".\\.venv\\Scripts\\python.exe -m ddpg.comparison --input results/worker-comparison-new --report docs/worker-comparison-new.md",
        "```", "", f"Saved evidence: [run summaries]({relative}/run-summary.csv), "
        f"[aggregate statistics]({relative}/aggregate.json), and [manifest]({relative}/manifest.json). "
        "Each run directory contains `config.json` (including collector process IDs/seeds), `episodes.csv`, "
        "`evaluation.csv`, `updates.csv` (every actor/critic loss), `transitions.csv` (unique tickets, worker IDs, "
        "policy versions, lag, queue delay and termination/truncation flags), `test_episodes.json`, "
        "`summary.json`, and the final checkpoint. Successful threshold crossings also save `threshold.pt`. "
        "Existing output directories are protected from overwrites. The benchmark's `--resume` skips completed "
        "runs with a matching manifest; an incomplete run must be moved to a different directory before retrying. "
        "Checkpoints are for evaluation, not exact training resumption.", "",
        "The comparison is also available interactively at the end of the existing Jupyter notebook.", "",
        "## References", "",
        "Gu, Holly, Lillicrap, and Levine (2017), [Deep Reinforcement Learning for Robotic Manipulation "
        "with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633), Section IV-A, motivates "
        "separating collectors from one trainer. The paper's asynchronous method is NAF; this project uses DDPG. "
        "[Python multiprocessing documentation](https://docs.python.org/3/library/multiprocessing.html) describes "
        "the spawn and queue primitives used for portable parallel collection.", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/worker-comparison")
    parser.add_argument("--report", default="docs/worker-comparison.md")
    args = parser.parse_args()
    write_report(args.input, args.report)
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
