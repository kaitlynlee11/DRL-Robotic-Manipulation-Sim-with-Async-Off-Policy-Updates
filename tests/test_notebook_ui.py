"""Notebook dependencies are optional for the original headless baseline."""
import asyncio
import json

import pytest

pytest.importorskip("ipywidgets")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from ddpg.notebook_ui import training_dashboard


def test_training_button_is_responsive_and_stop_saves(tmp_path):
    async def exercise():
        dashboard = training_dashboard(tmp_path)
        start, stop = dashboard.children[2].children
        start.click()
        await asyncio.sleep(0.1)
        assert start.disabled and not stop.disabled
        stop.click()
        assert stop.disabled

        async def wait_for_save():
            while start.disabled:
                await asyncio.sleep(0.05)
        await asyncio.wait_for(wait_for_save(), timeout=30)
        summaries = list(tmp_path.glob("*/summary.json"))
        assert len(summaries) == 1
        summary = json.loads(summaries[0].read_text())
        assert summary["status"] == "interrupted"
        assert (summaries[0].parent / "checkpoint.pt").exists()
        dashboard.close()

    asyncio.run(exercise())
