"""Train or evaluate the single-worker reaching baseline: python -m ddpg.train."""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .agent import Config, DDPG
from .env import make_env


def evaluate(agent, env, episodes, seed):
    returns, successes, distances = [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total, success = 0.0, False
        while True:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            total += reward
            success |= info["is_success"]
            if terminated or truncated:
                break
        returns.append(total)
        successes.append(success)
        distances.append(info["distance"])
    return dict(mean_return=float(np.mean(returns)), std_return=float(np.std(returns)),
                success_rate=float(np.mean(successes)), mean_final_distance=float(np.mean(distances)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/ddpg-seed0"))
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a saved model instead of training")
    parser.add_argument("--render", action="store_true", help="Show evaluation episodes")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.eval_episodes, args.batch_size, args.hidden) < 1:
        parser.error("Steps, evaluation counts, batch size, and hidden width must be positive")
    if args.warmup < 0 or args.noise < 0 or args.tolerance <= 0:
        parser.error("Warmup/noise must be nonnegative and tolerance must be positive")
    torch.set_num_threads(1)
    env = make_env(tolerance=args.tolerance)
    eval_env = make_env("human" if args.render else None, args.tolerance)
    try:
        if args.checkpoint:
            agent = DDPG.load(args.checkpoint, args.device)
            print(json.dumps(evaluate(agent, eval_env, args.eval_episodes, args.seed + 10_000), indent=2))
            return
        config = Config(batch_size=args.batch_size, hidden=args.hidden)
        agent = DDPG(env.observation_space.shape[0], env.action_space.low,
                     env.action_space.high, config, args.seed, args.device)
        # Refuse to overwrite an existing experiment directory.
        args.output.mkdir(parents=True, exist_ok=False)
        metadata = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        agent=asdict(config), gymnasium=__import__("gymnasium").__version__,
                        mujoco=__import__("mujoco").__version__, torch=torch.__version__, numpy=np.__version__)
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        obs, _ = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        episode_return, episode_length, episode_success, updates = 0.0, 0, False, 0
        start = time.perf_counter()
        with (args.output / "episodes.csv").open("w", newline="") as episode_file, \
                (args.output / "evaluation.csv").open("w", newline="") as eval_file:
            episode_writer, eval_writer = csv.writer(episode_file), csv.writer(eval_file)
            episode_writer.writerow(["step", "updates", "seconds", "return", "length", "success", "final_distance"])
            eval_writer.writerow(["step", "updates", "seconds", "mean_return", "std_return", "success_rate", "mean_final_distance"])

            def record_evaluation(step):
                metrics = evaluate(agent, eval_env, args.eval_episodes, args.seed + 10_000)
                eval_writer.writerow([step, updates, time.perf_counter() - start, *metrics.values()])
                eval_file.flush()
                print(f"step={step} updates={updates} {metrics}", flush=True)

            record_evaluation(0)
            for step in range(1, args.steps + 1):
                action = env.action_space.sample() if step <= args.warmup else agent.act(obs, args.noise)
                next_obs, reward, terminated, truncated, info = env.step(action)
                # Time-limit truncations bootstrap from the final observation, before reset.
                agent.replay.add(obs, action, reward, next_obs, terminated)
                obs = next_obs
                episode_return += reward
                episode_length += 1
                episode_success |= info["is_success"]
                if step >= args.warmup and agent.replay.size >= config.batch_size:
                    agent.update()
                    updates += 1
                if terminated or truncated:
                    episode_writer.writerow([step, updates, time.perf_counter() - start,
                                             episode_return, episode_length, int(episode_success), info["distance"]])
                    episode_file.flush()
                    obs, _ = env.reset()
                    episode_return, episode_length, episode_success = 0.0, 0, False
                if step % args.eval_every == 0 or step == args.steps:
                    record_evaluation(step)
                    agent.save(args.output / "checkpoint.pt")
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
