from pathlib import Path

import numpy as np

from exploration_sim.animation import Frame, render_gif
from exploration_sim.scoring import GroundTruth
from exploration_sim.worldgen import LAYOUTS, rasterize, sample_spawn


def test_render_gif(tmp_path: Path):
    grid, origin = rasterize(LAYOUTS["apartment"]())
    gt = GroundTruth(grid, 0.05, origin)
    x, y, _ = sample_spawn(grid, origin, seed=1)
    region = gt.reachable_free((x, y))
    traj = [(x + 0.1 * i, y) for i in range(20)]
    frames = []
    for k in range(1, 5):
        seen = np.zeros_like(region)
        r, c = gt.world_to_cell(x, y)
        seen[max(0, r - 10 * k) : r + 10 * k, max(0, c - 10 * k) : c + 10 * k] = True
        seen &= region
        frames.append(Frame(k * 5.0, seen, 5 * k, seen.sum() / region.sum()))
    out = tmp_path / "run.gif"
    render_gif(gt, region, frames, traj, (x, y), out, "apartment")
    assert out.stat().st_size > 1000
