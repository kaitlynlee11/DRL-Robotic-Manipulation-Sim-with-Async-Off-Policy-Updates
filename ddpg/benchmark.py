"""Run matched worker comparisons sequentially, rotating order across seeds."""
import argparse
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

from .parallel import ParallelExperiment, train_parallel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/worker-comparison")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--task", choices=("reach3d", "door"), default="reach3d")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--resume", action="store_true", help="Skip completed runs matching the manifest")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    settings = [ParallelExperiment(workers=workers, task=args.task, seed=seed, steps=args.steps)
                for index, seed in enumerate(args.seeds)
                for workers in ([1, 2, 4][index % 3:] + [1, 2, 4][:index % 3])]
    for item in settings:
        item.validate()
    root = Path(args.output)
    manifest = dict(runs=[asdict(s) for s in settings], schedule="sequential, cyclic worker-count order per seed")
    if args.resume:
        if json.loads((root / "manifest.json").read_text()) != manifest:
            parser.error("Existing manifest does not match requested experiments")
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for s in settings:
        directory = root / f"w{s.workers}-seed{s.seed}"
        if args.resume and (directory / "summary.json").exists():
            print(f"Skipping completed {directory}", flush=True)
            continue
        print(f"Starting {directory}", flush=True)
        def report(history, agent):
            row = history[-1]
            print(f"workers={s.workers} seed={s.seed} step={row['step']} "
                  f"success={row['success_rate']:.0%} return={row['mean_return']:.3f} "
                  f"critic={row['mean_critic_loss']} wall={row['wall_seconds']:.1f}s", flush=True)
        _, _, summary = train_parallel(s, directory, report)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
