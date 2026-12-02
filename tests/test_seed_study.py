import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ddpg.seed_study import curve_data, estimate


def test_seed_estimate_keeps_missing_thresholds_missing():
    assert estimate([None, np.nan]) is None
    result = estimate([10_000, None, 14_000], samples=1000)
    assert result["n"] == 2 and result["mean"] == 12_000
    assert 10_000 <= result["ci95_low"] <= result["mean"] <= result["ci95_high"] <= 14_000


def test_seed_bootstrap_weights_each_seed_equally_and_respects_time_support():
    runs = []
    for workers in (1, 2, 4):
        for seed in (0, 1):
            rows = []
            for step, time in ((0, seed + 1), (2000, seed + 8), (4000, seed + 15)):
                rows.append(dict(step=step, wall_seconds=time, mean_return=float(seed),
                    success_rate=float(seed), training_mean_return=float(seed), training_success_rate=float(seed)))
            runs.append(dict(summary={"workers": workers, "seed": seed}, history=rows))
    interaction = curve_data(runs, samples=1000)
    for series in interaction.values():
        for values in series.values():
            np.testing.assert_allclose(values["mean"], 0.5)
            assert (values["low"] <= 0.5).all() and (values["high"] >= 0.5).all()
    elapsed = curve_data(runs, "wall_seconds", samples=1000)
    assert elapsed[1]["success_rate"]["x"][0] == 2
    assert elapsed[1]["success_rate"]["x"][-1] == 15
