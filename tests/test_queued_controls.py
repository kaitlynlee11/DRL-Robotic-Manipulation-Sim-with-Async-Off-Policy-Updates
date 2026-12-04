import json
from dataclasses import asdict

import pytest

from ddpg.her import HERExperiment
from ddpg import queued_controls


def test_queue_preserves_all_settings_except_replay_and_requires_her_completion(tmp_path):
    her_root = tmp_path / "her"
    her_root.mkdir()
    specs = [asdict(HERExperiment(task=t,workers=w,seed=s)) for t in ("reach3d","door") for w in (1,2,4) for s in range(30)]
    (her_root / "manifest.json").write_text(json.dumps(dict(runs=specs)))
    for task in ("reach3d","door"):
        directory = her_root / f"{task}-her"
        directory.mkdir()
        (directory / "protocol.json").write_text(json.dumps(dict(source_sha256={},experiment_except_workers_seed=dict(replay_strategy="her"))))
    root = tmp_path / "controls"
    queued_controls.prepare(root,her_root)
    controls = json.loads((root / "manifest.json").read_text())["runs"]
    assert len(controls) == 180
    assert all({**u,"replay_strategy":"her"} == h for u,h in zip(controls,specs))
    status = her_root / "job-status.json"
    status.write_text(json.dumps(dict(phase="training")))
    assert not queued_controls.her_ready(her_root)
    status.write_text(json.dumps(dict(phase="failed")))
    assert not queued_controls.her_ready(her_root)
    status.write_text(json.dumps(dict(phase="completed")))
    with pytest.raises(ValueError,match="all 180"):
        queued_controls.her_ready(her_root)
    for spec in specs:
        directory = her_root / f"{spec['task']}-her" / f"w{spec['workers']}-seed{spec['seed']}"
        directory.mkdir()
        (directory / "summary.json").write_text("{}")
    assert queued_controls.her_ready(her_root)
    assert json.loads((root / "job-status.json").read_text())["phase"] == "waiting_for_her"


def test_combined_report_uses_seed_paired_fresh_controls(tmp_path,monkeypatch):
    monkeypatch.setattr(queued_controls,"WORKSPACE",tmp_path)
    (tmp_path / "docs").mkdir()
    her_root,root = tmp_path / "results/her",tmp_path / "results/controls"
    for task in ("reach3d","door"):
        for strategy,parent in (("her",her_root),("uniform",root)):
            for w in (1,2,4):
                for seed in range(30):
                    directory = parent / f"{task}-{strategy}" / f"w{w}-seed{seed}"
                    directory.mkdir(parents=True)
                    (directory / "summary.json").write_text(json.dumps(dict(
                        held_out_success_rate=0.9 if strategy=="her" else 0.8,
                        held_out_mean_return=2 if strategy=="her" else 1,
                        training_wall_seconds=15 if strategy=="her" else 10,threshold={})))
                    (directory / "test_episodes.json").write_text(json.dumps([dict(length=20)]))
    queued_controls.comparison_report(root,her_root)
    stats=json.loads((root / "paired-matched-input-statistics.json").read_text())
    assert stats["door"]["4"]["held_out_success_rate"]["mean"] == pytest.approx(0.1)
    assert stats["reach3d"]["1"]["training_wall_seconds"]["mean"] == 5
    text=(tmp_path / "docs/her-vs-uniform-matched-inputs-30-seed-comparison.md").read_text()
    assert "180 fresh uniform controls" in text
    assert "identical goal-conditioned inputs" in text
