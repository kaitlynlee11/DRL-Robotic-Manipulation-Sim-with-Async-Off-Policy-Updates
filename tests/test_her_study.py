import json

from ddpg.her_study import status_snapshot


def test_comparison_dashboard_counts_all_task_replay_worker_groups(tmp_path):
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="training", started_epoch=0)))
    empty = status_snapshot(tmp_path)
    assert empty["completed"] == 0 and empty["remaining_seconds"] is None
    for task in ("reach3d", "door"):
        for replay in ("uniform", "her"):
            for w in (1, 2, 4):
                directory = tmp_path / f"{task}-{replay}" / f"w{w}-seed0"
                directory.mkdir(parents=True)
                (directory / "summary.json").write_text(json.dumps(dict(held_out_success_rate=0.8, training_wall_seconds=10)))
    snapshot = status_snapshot(tmp_path)
    assert snapshot["completed"] == 12
    assert len(snapshot["groups"]) == 12
    assert snapshot["remaining_seconds"] == 3480
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="training",started_epoch=0,
        planned_runs=180,comparison_mode="historical_uniform")))
    revised = status_snapshot(tmp_path)
    assert revised["completed"] == 6
    assert len(revised["groups"]) == 6
    assert {g["replay"] for g in revised["groups"]} == {"her"}
