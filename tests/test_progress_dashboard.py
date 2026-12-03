import json
from pathlib import Path

from ddpg.progress_dashboard import snapshot


def test_dashboard_does_not_confuse_finished_runs_with_finished_analysis(tmp_path):
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="auditing", started_epoch=0)))
    directory = tmp_path / "w2-seed0"
    directory.mkdir()
    (directory / "summary.json").write_text(json.dumps(dict(workers=2, training_wall_seconds=80,
                                                           held_out_success_rate=0.95)))
    state = snapshot(tmp_path)
    assert state["completed"] == 1 and state["phase"] == "auditing"
    assert state["groups"][1]["success"] == 0.95
    assert state["remaining"] == 80 * 89


def test_dashboard_handles_partial_live_csv_and_preserves_error(tmp_path):
    (tmp_path / "job-status.json").write_text(json.dumps(dict(phase="failed", started_epoch=0, error="test error")))
    directory = tmp_path / "w4-seed3"
    directory.mkdir()
    (directory / "evaluation.csv").write_text("step,updates,success_rate\n2000,1000,0.8\n4000,")
    state = snapshot(tmp_path)
    assert state["phase"] == "failed" and state["error"] == "test error"
    assert state["completed"] == 0
    assert state["points"] == [dict(workers=4, updates=1000, success_rate=0.8, seeds=1)]
