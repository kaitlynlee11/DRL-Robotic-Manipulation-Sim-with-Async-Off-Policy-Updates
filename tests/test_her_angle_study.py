import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

from ddpg.her import HERReplayBuffer, HERExperiment
from ddpg.parallel import train_parallel


def test_angle_logging_preserves_samples_and_reports_fallbacks(tmp_path):
    buffers = [HERReplayBuffer(16, 3, 100, 7, "door", probability=.8) for _ in range(2)]
    for replay in buffers:
        for episode in range(4):
            for i in range(12):
                obs = np.zeros(16, np.float32)
                obs[12], obs[-2] = i * .03, np.pi/4
                next_obs = obs.copy()
                next_obs[12] += .03
                replay.add_for_worker(0, obs, np.zeros(3), -.1, next_obs, False, i == 11)
    path = tmp_path / "goals.bin"
    buffers[1].start_goal_log(path)
    for _ in range(10):
        plain, logged = [b.sample(32, "cpu") for b in buffers]
        for a, b in zip(plain, logged):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
    buffers[1].close_goal_log()
    data = np.fromfile(path, dtype=HERReplayBuffer.goal_log_dtype)
    assert len(data) == 320
    np.testing.assert_array_equal(data["update"], np.repeat(np.arange(1, 11), 32))
    assert np.count_nonzero(data["status"] == 1) == buffers[1].relabeled
    assert np.count_nonzero(data["status"] >= 2) == buffers[1].rejected
    np.testing.assert_allclose(data["used_angle"][data["status"] != 1], np.pi/4)
    assert np.isnan(data["candidate_angle"][data["status"] == 0]).all()


def test_parallel_angle_log_covers_every_update(tmp_path):
    settings = HERExperiment(task="door", workers=1, seed=0, her_probability=.4,
        log_sampled_goals=True, steps=256, warmup=128, eval_every=128,
        eval_episodes=1, test_episodes=1)
    _, _, summary = train_parallel(settings, tmp_path / "run")
    data = np.fromfile(tmp_path / "run/sampled-goals.bin", dtype=HERReplayBuffer.goal_log_dtype)
    assert len(data) == summary["updates"] * 128
    assert np.count_nonzero(data["status"] == 1) == summary["her_relabeled"]


@pytest.mark.parametrize("seed_count,probabilities", [(5, (.8, .4)), (10, (.8, .4)), (10, (.8, .4, .2))])
def test_report_writes_curves_and_paired_comparison(tmp_path, monkeypatch, seed_count, probabilities):
    from ddpg import her_angle_study as study
    from ddpg.agent import Config
    specs = [asdict(HERExperiment(task="door", workers=w, seed=s, her_probability=p,
        log_sampled_goals=True)) for w in (1, 2, 4) for p in probabilities for s in range(seed_count)]
    agent = asdict(Config(hidden=128, actor_lr=1e-3, gamma=.98))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(runs=specs, agent=agent)))
    data = np.zeros(100, dtype=HERReplayBuffer.goal_log_dtype)
    data["update"] = np.repeat(np.arange(1000, 19001, 2000), 10)
    data["used_angle"], data["status"] = .3, 1
    data["candidate_angle"] = .3
    summary = dict(held_out_success_rate=1., held_out_mean_return=44., training_wall_seconds=140.)
    monkeypatch.setattr(study, "audit", lambda path: (summary, data))
    destination = tmp_path / "report.md"
    monkeypatch.setattr(study, "REPORT", destination)
    for spec in specs:
        path = study.directory(tmp_path, spec)
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(dict(experiment=spec, agent=agent)))
        with (path / "evaluation.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["step", "wall_seconds", "mean_return", "success_rate", "mean_critic_loss"])
            writer.writeheader()
            for step in range(0, 20001, 2000):
                writer.writerow(dict(step=step, wall_seconds=step/100, mean_return=40., success_rate=1., mean_critic_loss=.1))
    study.report(tmp_path)
    assert "## Evidence from this rerun" in destination.read_text()
    assert "inconclusive" in destination.read_text()
    assert f"Completed {seed_count*3*len(probabilities)} fresh runs" in destination.read_text()
    if .2 in probabilities:
        assert "0.2 minus 0.8" in destination.read_text()
        assert "0.2 minus 0.4" in destination.read_text()
        with (tmp_path / "run-results.csv").open() as file:
            assert len(list(csv.DictReader(file))) == 90
    for name in ("learning-curves-step.png", "learning-curves-wall_seconds.png", "goal-angles.png", "run-results.csv", "goal-angle-summary.csv"):
        assert (tmp_path / name).stat().st_size > 0


def test_extension_waits_without_mutating_manifest_and_retains_settings(tmp_path, monkeypatch):
    import hashlib
    from ddpg import her_angle_study as study
    from ddpg.her_angle_dashboard import snapshot
    specs = [asdict(HERExperiment(task="door", workers=w, seed=s, her_probability=p,
        log_sampled_goals=True)) for s in range(5) for w in (1, 2, 4) for p in (.8, .4)]
    hashes = {name: hashlib.sha256((study.WORKSPACE / "ddpg" / name).read_bytes()).hexdigest()
              for name in ("agent.py", "tasks.py", "parallel.py", "her.py", "experiment.py")}
    original = json.dumps(dict(runs=specs, seeds=list(range(5)), source_sha256=hashes))
    (tmp_path / "manifest.json").write_text(original)
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="training", planned_runs=30, started_epoch=1)))
    extension = study.queue_extension(tmp_path)
    assert extension["seeds"] == list(range(5,10))
    assert (tmp_path / "manifest.json").read_text() == original
    live = snapshot(tmp_path)
    assert live["planned_runs"] == 60 and live["seeds"] == list(range(10))
    assert all(g["planned"] == 10 for g in live["groups"])
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="completed")))
    invoked = []
    monkeypatch.setattr(study, "run", lambda root: invoked.append(root))
    study.extend(tmp_path)
    expanded = json.loads((tmp_path / "manifest.json").read_text())
    assert expanded["runs"][:30] == specs
    assert len(expanded["runs"]) == 60
    assert len({(s["seed"], s["workers"], s["her_probability"]) for s in expanded["runs"]}) == 60
    for spec in expanded["runs"][30:]:
        assert {k:v for k,v in spec.items() if k not in ("seed", "workers", "her_probability")} == {
            k:v for k,v in specs[0].items() if k not in ("seed", "workers", "her_probability")}
    assert invoked == [tmp_path]


def test_add_fraction_preserves_completed_runs_and_dashboard_total(tmp_path):
    import hashlib
    from ddpg import her_angle_study as study
    from ddpg.her_angle_dashboard import snapshot
    specs = [asdict(HERExperiment(task="door", workers=w, seed=s, her_probability=p,
        log_sampled_goals=True)) for s in range(10) for w in (1, 2, 4) for p in (.8, .4)]
    hashes = {name: hashlib.sha256((study.WORKSPACE / "ddpg" / name).read_bytes()).hexdigest()
              for name in ("agent.py", "tasks.py", "parallel.py", "her.py", "experiment.py")}
    (tmp_path / "manifest.json").write_text(json.dumps(dict(runs=specs, fractions=[.8,.4], seeds=list(range(10)), source_sha256=hashes)))
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="completed", planned_runs=60, completed=60, started_epoch=1)))
    (tmp_path / "extension-status.json").write_text(json.dumps(dict(phase="completed", planned_runs=60, all_seeds=list(range(10)))))
    study.add_fraction(tmp_path, .2)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["runs"][:60] == specs
    assert len(manifest["runs"]) == 90
    assert manifest["fractions"] == [.8,.4,.2]
    assert {(s["seed"],s["workers"]) for s in manifest["runs"][60:]} == {(s,w) for s in range(10) for w in (1,2,4)}
    for spec in manifest["runs"][60:]:
        assert spec == dict(specs[0], seed=spec["seed"], workers=spec["workers"], her_probability=.2)
    live = snapshot(tmp_path)
    assert live["planned_runs"] == 90
    assert live["probabilities"] == [.8,.4,.2]
    assert len(live["groups"]) == 9
    assert (tmp_path / "comparison-before-p0.2/manifest.json").exists()
    with pytest.raises(ValueError, match="already"):
        study.write_status(tmp_path, phase="completed")
        study.add_fraction(tmp_path, .2)
