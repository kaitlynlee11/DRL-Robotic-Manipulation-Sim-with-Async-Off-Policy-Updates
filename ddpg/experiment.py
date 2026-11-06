"""Measured single-agent experiments shared by the notebook and CLI."""
import argparse
import csv
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch

from .agent import Config, DDPG
from .tasks import CartesianTask


@dataclass
class Experiment:
    task: str = "reach3d"
    seed: int = 0
    steps: int = 40_000
    warmup: int = 1000
    eval_every: int = 2000
    eval_episodes: int = 20
    required_success: float = 0.9
    consecutive_evaluations: int = 2
    test_episodes: int = 100


def evaluate_policy(agent, env, episodes, seed):
    rows = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total = 0.0
        for length in range(1, env.horizon + 1):
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            total += reward
            if terminated or truncated:
                break
        rows.append(dict(seed=seed + episode, success=bool(info["is_success"]),
                         return_=float(total), length=length, distance=info["distance"],
                         door_angle=info["door_angle"], target=info["target"]))
    return rows


def train_experiment(settings=None, output="results/reach3d-seed0", on_evaluation=None, stop_requested=None):
    settings = settings or Experiment()
    s = settings
    if min(s.steps, s.eval_every, s.eval_episodes, s.test_episodes, s.consecutive_evaluations) < 1:
        raise ValueError("Budgets and counts must be positive")
    if s.warmup < 0 or not 0 < s.required_success <= 1:
        raise ValueError("Invalid warmup or success threshold")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    config = Config(hidden=128, actor_lr=1e-3, gamma=0.98)
    env, eval_env = CartesianTask(s.task), CartesianTask(s.task)
    agent = DDPG(14, env.action_space.low, env.action_space.high, config, s.seed)
    metadata = dict(experiment=asdict(s), agent=asdict(config),
                    python=platform.python_version(), platform=platform.platform(),
                    processor=platform.processor(), torch_threads=torch.get_num_threads(),
                    device=str(agent.device), gymnasium=gymnasium.__version__,
                    mujoco=mujoco.__version__, torch=torch.__version__, numpy=np.__version__,
                    success_definition="Within 0.025 m for 5 consecutive steps" if s.task == "reach3d"
                    else "Door hinge >= 45 degrees for 5 consecutive steps",
                    train_seed=s.seed, monitoring_seed_start=10_000 + 1000 * s.seed,
                    test_seed_start=100_000 + 1000 * s.seed)
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    history = []
    first_success, first_training_success, criterion = None, None, None
    update_count = 0
    elapsed_evaluation = 0.0
    elapsed_callback = 0.0
    streak = 0
    start = time.perf_counter()

    def timing(step):
        wall = time.perf_counter() - start
        return dict(step=step, updates=update_count, wall_seconds=wall,
                    training_seconds=wall - elapsed_evaluation - elapsed_callback)

    def monitor(step):
        nonlocal elapsed_evaluation, elapsed_callback, first_success, streak, criterion
        measured = timing(step)  # Time to the policy, before its evaluation overhead.
        eval_start = time.perf_counter()
        trials = evaluate_policy(agent, eval_env, s.eval_episodes, metadata["monitoring_seed_start"])
        elapsed_evaluation += time.perf_counter() - eval_start
        successful = [r for r in trials if r["success"]]
        row = dict(**measured, success_rate=len(successful) / len(trials),
                   mean_return=float(np.mean([r["return_"] for r in trials])),
                   mean_distance=float(np.mean([r["distance"] for r in trials])),
                   mean_door_angle=float(np.mean([r["door_angle"] for r in trials])))
        if successful and first_success is None:
            first_success = dict(**measured, evaluation_seed=successful[0]["seed"],
                                 target=successful[0]["target"], episode_steps=successful[0]["length"])
            agent.save(output / "first_success.pt")
        streak = streak + 1 if row["success_rate"] >= s.required_success else 0
        if criterion is None and streak >= s.consecutive_evaluations:
            criterion = measured
        history.append(row)
        with (output / "evaluation.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        # Persist every evaluated policy, including the untrained reference.
        agent.save(output / "checkpoint.pt")
        if on_evaluation:
            callback_start = time.perf_counter()
            on_evaluation(history, agent)
            elapsed_callback += time.perf_counter() - callback_start
        return row

    interrupted = False
    failed = False
    step = 0
    try:
        obs, _ = env.reset(seed=s.seed)
        env.action_space.seed(s.seed)
        monitor(0)
        with (output / "episodes.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["step", "return", "length", "success", "distance", "door_angle"])
            writer.writeheader()
            episode_return, episode_length = 0.0, 0
            for step in range(1, s.steps + 1):
                if stop_requested and stop_requested():
                    step -= 1
                    interrupted = True
                    break
                noise = max(0.05, 0.2 * (1 - step / s.steps))
                action = env.action_space.sample() if step <= s.warmup else agent.act(obs, noise)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.replay.add(obs, action, reward, next_obs, terminated)
                obs = next_obs
                if step > s.warmup and agent.replay.size >= config.batch_size:
                    agent.update()
                    update_count += 1
                episode_return += reward
                episode_length += 1
                if info["is_success"] and first_training_success is None:
                    first_training_success = timing(step)
                if terminated or truncated:
                    writer.writerow({"step": step, "return": episode_return, "length": episode_length,
                                     "success": int(info["is_success"]), "distance": info["distance"],
                                     "door_angle": info["door_angle"]})
                    file.flush()
                    obs, _ = env.reset()
                    episode_return, episode_length = 0.0, 0
                if step % s.eval_every == 0 or step == s.steps:
                    monitor(step)
                    if criterion is not None:
                        break
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exception:
        failed = True
        (output / "failure.json").write_text(json.dumps({"error": repr(exception), "step": step}, indent=2),
                                            encoding="utf-8")
        raise
    finally:
        try:
            if not failed:
                # If interrupted between evaluation points, save/evaluate the final policy too.
                if not history or history[-1]["step"] != step:
                    monitor(step)
                final_timing = timing(step)
                test = evaluate_policy(agent, eval_env, s.test_episodes, metadata["test_seed_start"])
                (output / "test_episodes.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
                summary = dict(task=s.task, seed=s.seed, status="interrupted" if interrupted else
                               "criterion_met" if criterion else "budget_exhausted", **final_timing,
                               first_training_success=first_training_success,
                               first_evaluation_success=first_success, reliable_success=criterion,
                               held_out_success_rate=float(np.mean([r["success"] for r in test])),
                               held_out_episodes=s.test_episodes, evaluation_seconds=elapsed_evaluation,
                               visualization_seconds=elapsed_callback)
                (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        finally:
            env.close()
            eval_env.close()
    return agent, history, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["reach3d", "door"], default="reach3d")
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    def report(history, agent):
        print(json.dumps(history[-1]), flush=True)
    _, _, summary = train_experiment(Experiment(task=args.task, steps=args.steps, seed=args.seed,
                                               eval_every=args.eval_every), args.output, report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
