"""Asynchronous collectors feeding one DDPG learner and one replay buffer.

Collectors own environments and inference-only actor copies. The learner alone
owns replay, actor/critic optimizers, and target networks. A locked shared-memory
actor snapshot is refreshed periodically; there are no concurrent optimizer writes.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import queue
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch

from .agent import Actor, Config, DDPG
from .experiment import evaluate_policy
from .tasks import CartesianTask


def make_worker_env(settings):
    if getattr(settings, "goal_conditioned", False):
        from .her import GoalTask
        return GoalTask(settings.task)
    return CartesianTask(settings.task)


@dataclass
class ParallelExperiment:
    workers: int = 1
    task: str = "reach3d"
    seed: int = 0
    steps: int = 20_000
    warmup: int = 1000
    eval_every: int = 2000
    eval_episodes: int = 20
    test_episodes: int = 100
    required_success: float = 0.9
    consecutive_evaluations: int = 2
    chunk_size: int = 16
    publish_every: int = 64  # learner updates, identical for every worker count
    worker_timeout: float = 90.0

    def validate(self):
        if self.workers not in (1, 2, 4):
            raise ValueError("Use 1, 2, or 4 workers")
        if self.task not in ("reach3d", "door"):
            raise ValueError("Unsupported task")
        if min(self.steps, self.eval_every, self.eval_episodes, self.test_episodes,
               self.chunk_size, self.publish_every, self.consecutive_evaluations) < 1:
            raise ValueError("Counts and intervals must be positive")
        if self.warmup < 0 or self.worker_timeout <= 0 or not 0 < self.required_success <= 1:
            raise ValueError("Invalid warmup, timeout, or success threshold")


def _put_interruptibly(channel, message, stop):
    while not stop.is_set():
        try:
            channel.put(message, timeout=0.2)
            return True
        except queue.Full:
            pass
    return False


def _collector(worker_id, settings, config, shared_parameters, policy_version, policy_lock,
               reservation, messages, ready, start_gate, stop):
    env = None
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        env = make_worker_env(settings)
        seed = settings.seed + 1_000_003 * worker_id
        rng = np.random.default_rng(seed)
        env.action_space.seed(seed)
        actor = Actor(env.observation_space.shape[0], env.action_space.low, env.action_space.high, config.hidden).eval()
        version = -1
        obs, _ = env.reset(seed=seed)
        episode_return, episode_length, episode_index = 0.0, 0, 0
        ready.put({"worker": worker_id, "pid": os.getpid(), "seed": seed})
        start_gate.wait()
        while not stop.is_set():
            # A reservation gives every executed action a unique global ticket.
            # Exactly settings.steps actions are executed across all collectors.
            with reservation.get_lock():
                begin = reservation.value
                count = min(settings.chunk_size, settings.steps - begin)
                reservation.value += count
            if count == 0:
                break
            with policy_lock:
                if version != policy_version.value:
                    vector = np.frombuffer(shared_parameters, dtype=np.float32).copy()
                    torch.nn.utils.vector_to_parameters(torch.from_numpy(vector), actor.parameters())
                    version = policy_version.value
            transitions = []
            for ticket in range(begin, begin + count):
                if stop.is_set():
                    return
                if ticket < settings.warmup:
                    action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action = actor(torch.as_tensor(obs)).numpy()
                    noise = max(0.05, 0.2 * (1 - (ticket + 1) / settings.steps))
                    action = np.clip(action + rng.normal(size=3) * noise, -1, 1).astype(np.float32)
                next_obs, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                episode_length += 1
                episode = None
                if terminated or truncated:
                    episode = dict(episode=episode_index, episode_return=episode_return,
                                   length=episode_length, success=int(info["is_success"]),
                                   distance=info["distance"], door_angle=info["door_angle"])
                    episode_index += 1
                    episode_return, episode_length = 0.0, 0
                transitions.append((ticket, obs, action, reward, next_obs, terminated,
                                    truncated, episode, version, time.perf_counter()))
                obs = next_obs
                if terminated or truncated:
                    obs, _ = env.reset()
            if not _put_interruptibly(messages, ("data", worker_id, transitions), stop):
                return
        _put_interruptibly(messages, ("done", worker_id, None), stop)
    except BaseException:
        _put_interruptibly(messages, ("error", worker_id, traceback.format_exc()), stop)
        raise
    finally:
        if env is not None:
            env.close()


def train_parallel(settings=None, output="results/parallel/w1-seed0", on_evaluation=None):
    s = settings or ParallelExperiment()
    s.validate()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.set_num_threads(1)
    config = Config(hidden=128, actor_lr=1e-3, gamma=0.98)
    eval_env = make_worker_env(s)
    if getattr(s, "algorithm", "ddpg") == "naf":
        from .naf import NAF, NAFConfig
        config = NAFConfig(learning_rate=getattr(s, "learning_rate", 0.001))
        if getattr(s, "learning_rate_schedule", None) == "linear":
            from .naf_decay import NAFLinearDecay
            agent = NAFLinearDecay(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high,
                                   config, s.seed, final_learning_rate=s.final_learning_rate, total_updates=s.steps-s.warmup)
        else:
            agent = NAF(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high, config, s.seed)
    else:
        agent = DDPG(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high, config, s.seed)
    if getattr(s, "replay_strategy", "uniform") == "her":
        from .her import HERReplayBuffer
        agent.replay = HERReplayBuffer(agent.obs_dim, 3, config.capacity, s.seed, s.task, s.her_probability)
        if getattr(s, "log_sampled_goals", False):
            agent.replay.start_goal_log(output / "sampled-goals.bin")
    ctx = mp.get_context("spawn")
    vector = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().numpy()
    shared_parameters = ctx.RawArray("f", len(vector))
    np.frombuffer(shared_parameters, dtype=np.float32)[:] = vector
    policy_lock, policy_version = ctx.Lock(), ctx.Value("q", 0, lock=False)
    reservation = ctx.Value("q", 0)
    stop, start_gate = ctx.Event(), ctx.Event()
    # Fixed queue capacity across configurations, avoiding an extra replay-age
    # confound from giving four collectors four times the queue capacity.
    messages, ready = ctx.Queue(maxsize=8), ctx.Queue()
    processes = []
    worker_info, history, all_returns, all_successes = [], [], [], []
    counts = [0] * s.workers
    updates, steps, done = 0, 0, set()
    loss_window, reward_window, success_window = [], [], []
    recent_losses = deque(maxlen=2000)
    lag_window, delay_window = [], []
    total_lag, max_lag = 0, 0
    threshold, streak = None, 0
    eval_seconds, optimization_seconds, queue_wait_seconds = 0.0, 0.0, 0.0
    worker_start = time.perf_counter()
    metadata = dict(experiment=asdict(s), agent=asdict(config),
                    algorithm=getattr(s, "algorithm", "ddpg"),
                    python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
                    device="cpu", torch_threads_per_process=1, cpu_count=os.cpu_count(),
                    gymnasium=gymnasium.__version__, mujoco=mujoco.__version__,
                    torch=torch.__version__, numpy=np.__version__, start_method="spawn",
                    transition_queue_chunks=8, monitoring_seed_start=10_000 + 1000 * s.seed,
                    test_seed_start=100_000 + 1000 * s.seed,
                    door_reward_version=eval_env.unwrapped.door_reward_version if s.task == "door" else None,
                    replay_strategy=getattr(s, "replay_strategy", "uniform"),
                    observation_dim=agent.obs_dim,
                    success_definition="Within 0.025 m for 5 consecutive steps" if s.task == "reach3d"
                    else "Door >= 45 degrees for 5 consecutive steps")

    def publish():
        flat = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().numpy()
        with policy_lock:
            np.frombuffer(shared_parameters, dtype=np.float32)[:] = flat
            policy_version.value = updates

    def check_health():
        failed = [(i, p.exitcode) for i, p in enumerate(processes) if p.exitcode not in (None, 0)]
        if failed:
            raise RuntimeError(f"Collector process failed: {failed}")

    def monitor(writer, file):
        nonlocal eval_seconds, streak, threshold
        eval_start = time.perf_counter()
        trials = evaluate_policy(agent, eval_env, s.eval_episodes, metadata["monitoring_seed_start"])
        eval_seconds += time.perf_counter() - eval_start
        row = dict(step=steps, updates=updates, wall_seconds=time.perf_counter() - start,
                   mean_return=float(np.mean([t["return_"] for t in trials])),
                   success_rate=float(np.mean([t["success"] for t in trials])),
                   training_mean_return=float(np.mean(reward_window)) if reward_window else None,
                   training_success_rate=float(np.mean(success_window)) if success_window else None,
                   completed_episodes=len(all_returns),
                   mean_critic_loss=float(np.mean(loss_window)) if loss_window else None,
                   mean_policy_lag=float(np.mean(lag_window)) if lag_window else None,
                   max_policy_lag=max(lag_window, default=0),
                   mean_queue_delay_seconds=float(np.mean(delay_window)) if delay_window else None)
        row["her_fraction"] = getattr(agent.replay, "relabeled", 0) / max(1, getattr(agent.replay, "sampled", 0))
        streak = streak + 1 if row["success_rate"] >= s.required_success else 0
        if threshold is None and streak >= s.consecutive_evaluations:
            threshold = dict(step=steps, updates=updates, wall_seconds=row["wall_seconds"])
            agent.save(output / "threshold.pt")
        writer.writerow(row)
        file.flush()
        history.append(row)
        agent.save(output / "checkpoint.pt")
        loss_window.clear()
        reward_window.clear()
        success_window.clear()
        lag_window.clear()
        delay_window.clear()
        if on_evaluation:
            on_evaluation(history, agent)

    try:
        for worker_id in range(s.workers):
            process = ctx.Process(target=_collector, name=f"collector-{worker_id}", args=(
                worker_id, s, config, shared_parameters, policy_version, policy_lock,
                reservation, messages, ready, start_gate, stop))
            process.start()
            processes.append(process)
        while len(worker_info) < s.workers:
            try:
                worker_info.append(ready.get(timeout=0.5))
            except queue.Empty:
                check_health()
                if time.perf_counter() - worker_start > s.worker_timeout:
                    raise TimeoutError("Collectors did not initialize in time")
        startup_seconds = time.perf_counter() - start
        metadata["workers"] = sorted(worker_info, key=lambda item: item["worker"])
        (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with (output / "episodes.csv").open("w", newline="") as episode_file, \
                (output / "updates.csv").open("w", newline="") as update_file, \
                (output / "evaluation.csv").open("w", newline="") as eval_file, \
                (output / "transitions.csv").open("w", newline="") as transition_file:
            episodes = csv.DictWriter(episode_file, fieldnames=["step", "worker", "episode", "episode_return",
                                                               "length", "success", "distance", "door_angle"])
            losses = csv.DictWriter(update_file, fieldnames=["step", "update", "wall_seconds", "actor_loss", "critic_loss"])
            evaluations = csv.DictWriter(eval_file, fieldnames=["step", "updates", "wall_seconds", "mean_return", "success_rate",
                "training_mean_return", "training_success_rate", "completed_episodes", "mean_critic_loss",
                "mean_policy_lag", "max_policy_lag", "mean_queue_delay_seconds", "her_fraction"])
            transitions = csv.writer(transition_file)
            for writer in (episodes, losses, evaluations):
                writer.writeheader()
            transitions.writerow(["step", "ticket", "worker", "policy_version", "policy_lag", "queue_delay_seconds", "terminated", "truncated"])
            monitor(evaluations, eval_file)
            start_gate.set()
            last_message = time.perf_counter()
            while steps < s.steps:
                wait_start = time.perf_counter()
                try:
                    kind, worker, payload = messages.get(timeout=0.5)
                except queue.Empty:
                    check_health()
                    if len(done) == s.workers or time.perf_counter() - last_message > s.worker_timeout:
                        raise RuntimeError("Collectors stopped producing transitions before the budget was filled")
                    continue
                finally:
                    queue_wait_seconds += time.perf_counter() - wait_start
                last_message = time.perf_counter()
                if kind == "error":
                    raise RuntimeError(f"Collector {worker} failed:\n{payload}")
                if kind == "done":
                    done.add(worker)
                    continue
                for ticket, obs, action, reward, next_obs, terminated, truncated, episode, version, produced_at in payload:
                    lag = updates - version
                    delay = time.perf_counter() - produced_at
                    total_lag += lag
                    max_lag = max(max_lag, lag)
                    lag_window.append(lag)
                    delay_window.append(delay)
                    if hasattr(agent.replay, "add_for_worker"):
                        agent.replay.add_for_worker(worker, obs, action, reward, next_obs, terminated, truncated)
                    else:
                        agent.replay.add(obs, action, reward, next_obs, terminated)
                    steps += 1
                    counts[worker] += 1
                    transitions.writerow([steps, ticket, worker, version, lag, delay, int(terminated), int(truncated)])
                    if steps > s.warmup and agent.replay.size >= config.batch_size:
                        update_start = time.perf_counter()
                        actor_loss, critic_loss = agent.update()
                        optimization_seconds += time.perf_counter() - update_start
                        if not all(np.isfinite(value) for value in (actor_loss, critic_loss) if value is not None):
                            raise FloatingPointError("Non-finite learner loss")
                        updates += 1
                        loss_window.append(critic_loss)
                        recent_losses.append(critic_loss)
                        losses.writerow(dict(step=steps, update=updates, wall_seconds=time.perf_counter() - start,
                                             actor_loss=actor_loss, critic_loss=critic_loss))
                        if updates % s.publish_every == 0:
                            publish()
                    if episode is not None:
                        episodes.writerow(dict(step=steps, worker=worker, **episode))
                        all_returns.append(episode["episode_return"])
                        all_successes.append(episode["success"])
                        reward_window.append(episode["episode_return"])
                        success_window.append(episode["success"])
                    if steps % s.eval_every == 0 or steps == s.steps:
                        for file in (episode_file, update_file, transition_file):
                            file.flush()
                        monitor(evaluations, eval_file)
            check_health()
    except BaseException as exception:
        (output / "failure.json").write_text(json.dumps(dict(error=repr(exception), steps=steps,
                                                             traceback=traceback.format_exc()), indent=2), encoding="utf-8")
        eval_env.close()
        raise
    finally:
        stop.set()
        if hasattr(agent.replay, "close_goal_log"):
            agent.replay.close_goal_log()
        start_gate.set()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            process.close()
        for channel in (messages, ready):
            channel.cancel_join_thread()
            channel.close()
    training_wall = time.perf_counter() - start
    try:
        test = evaluate_policy(agent, eval_env, s.test_episodes, metadata["test_seed_start"])
    finally:
        eval_env.close()
    (output / "test_episodes.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    summary = dict(workers=s.workers, seed=s.seed, task=s.task, steps=steps, updates=updates,
                   reserved_interactions=reservation.value, worker_interactions=counts,
                   status="completed", threshold=threshold, startup_seconds=startup_seconds,
                   training_wall_seconds=training_wall, total_wall_seconds=time.perf_counter() - start,
                   monitoring_evaluation_seconds=eval_seconds, optimization_seconds=optimization_seconds,
                   queue_wait_seconds=queue_wait_seconds, interactions_per_second=steps / training_wall,
                   average_training_episodic_reward=float(np.mean(all_returns)) if all_returns else None,
                   training_success_rate=float(np.mean(all_successes)) if all_successes else None,
                   final_evaluation_return=history[-1]["mean_return"],
                   final_evaluation_success_rate=history[-1]["success_rate"],
                   held_out_mean_return=float(np.mean([t["return_"] for t in test])),
                   held_out_success_rate=float(np.mean([t["success"] for t in test])),
                   last_2000_mean_critic_loss=float(np.mean(recent_losses)) if recent_losses else None,
                   mean_policy_lag=total_lag / steps, max_policy_lag=max_lag)
    summary["replay_strategy"] = getattr(s, "replay_strategy", "uniform")
    summary["algorithm"] = getattr(s, "algorithm", "ddpg")
    summary["training_type"] = f"{summary['algorithm'].upper()} / asynchronous {s.workers}-worker collection / centralized learner / {summary['replay_strategy']} replay"
    summary["goal_conditioned"] = getattr(s, "goal_conditioned", False)
    summary["her_sampled"] = getattr(agent.replay, "sampled", 0)
    summary["her_relabeled"] = getattr(agent.replay, "relabeled", 0)
    summary["her_rejected"] = getattr(agent.replay, "rejected", 0)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return agent, history, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--task", choices=("reach3d", "door"), default="reach3d")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    def report(history, agent):
        print(json.dumps(dict(workers=args.workers, seed=args.seed, **history[-1])), flush=True)
    _, _, summary = train_parallel(ParallelExperiment(workers=args.workers, task=args.task,
        seed=args.seed, steps=args.steps), args.output, report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
