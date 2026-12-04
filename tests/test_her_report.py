import csv
import json

import numpy as np
import pytest

from ddpg import her_study, seed_study, comparison


@pytest.mark.parametrize("mode", ["same_root", "historical", "separate"])
def test_comparison_reports_merge_existing_task_fields(tmp_path, monkeypatch, mode):
    historical = mode == "historical"
    root = tmp_path / "results" / "fixture"
    root.mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(her_study, "WORKSPACE", tmp_path)
    metrics = {key:dict(mean=value, std=0) for key,value in
               (("final_evaluation_return",1), ("held_out_success_rate",0.8), ("training_wall_seconds",10))}
    monkeypatch.setattr(seed_study, "export_study", lambda path: dict(groups={
        w:dict(metrics=metrics,criterion_reached=30) for w in (1,2,4)}))
    def fake_runs(path):
        task, strategy = path.name.rsplit("-", 1)
        return [dict(summary=dict(task=task, workers=w, seed=0, held_out_success_rate=0.8,
            training_wall_seconds=10, her_relabeled=8 if strategy=="her" else 0,
            her_sampled=10 if strategy=="her" else 0)) for w in (1,2,4)], {}
    monkeypatch.setattr(seed_study, "audited_runs", fake_runs)
    if historical:
        (root / "job-status.json").write_text(json.dumps(dict(comparison_mode="historical_uniform")))
        for task, location in her_study.HISTORICAL_BASELINES.items():
            directory = tmp_path / location
            directory.mkdir(parents=True)
            (directory / "study-summary.json").write_text(json.dumps(dict(groups={
                str(w):dict(metrics=metrics,criterion_reached=30) for w in (1,2,4)})))
        def historical_runs(path):
            task = "reach3d" if path.name == "worker-comparison-30-seeds" else "door"
            raw, _ = fake_runs(root / f"{task}-uniform")
            for item in raw:
                item["summary"].pop("her_relabeled")
                item["summary"].pop("her_sampled")
            return raw
        monkeypatch.setattr(comparison, "load_runs", historical_runs)
    point = dict(x=np.array([0,20000]),mean=np.array([0,0.8]),low=np.array([0,0.7]),high=np.array([0,0.9]))
    monkeypatch.setattr(seed_study, "curve_data", lambda runs,axis: {
        w:{key:point for key in seed_study.METRICS} for w in (1,2,4)})
    uniform_root = tmp_path / "results/controls" if mode == "separate" else None
    if uniform_root:
        uniform_root.mkdir()
    tag = "-matched-inputs" if uniform_root else ""
    her_study.generate_reports(root, uniform_root=uniform_root, report_tag="matched-inputs" if uniform_root else None)
    for task in ("reach3d","door"):
        assert (tmp_path / "docs" / f"her-{task}{tag}-30-seed-results.md").exists()
        with (root / f"{task}{tag}-run-results.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 6
        assert {row["task"] for row in rows} == {task}
        assert {row["replay"] for row in rows} == {"her","uniform"}
        if historical:
            report = (tmp_path / "docs" / f"her-{task}-30-seed-results.md").read_text()
            assert "historical-baseline comparison" in report
            assert "does not isolate" in report
