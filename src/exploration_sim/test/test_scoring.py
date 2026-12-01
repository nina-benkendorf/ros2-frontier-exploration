import math
from pathlib import Path

import numpy as np

from exploration_sim.scoring import GroundTruth, SlamSnapshot, coverage
from exploration_sim.worldgen import LAYOUTS, rasterize, sample_spawn, write_map


def test_map_roundtrip_and_full_coverage(tmp_path: Path):
    grid, origin = rasterize(LAYOUTS["apartment"]())
    write_map(grid, origin, tmp_path / "apt")
    gt = GroundTruth.load(tmp_path / "apt.yaml")
    assert np.array_equal(gt.grid, grid)

    x, y, _ = sample_spawn(gt.grid, gt.origin, seed=3, resolution=gt.resolution)
    region = gt.reachable_free((x, y))
    assert region.sum() > 0.9 * (grid == 0).sum()

    # A SLAM map identical to ground truth, expressed in a frame rotated and
    # shifted to the spawn pose, must score 100 %.
    yaw = 0.7
    known = np.where(grid == 0, 0, 100).astype(np.int16)
    # Build the SLAM grid by resampling ground truth into the spawn frame.
    res = gt.resolution
    size = int(30 / res)
    slam = np.full((size, size), -1, dtype=np.int16)
    sorigin = (-15.0, -15.0)
    rr, cc = np.mgrid[0:size, 0:size]
    lx = sorigin[0] + (cc + 0.5) * res
    ly = sorigin[1] + (rr + 0.5) * res
    wx = x + math.cos(yaw) * lx - math.sin(yaw) * ly
    wy = y + math.sin(yaw) * lx + math.cos(yaw) * ly
    gr = np.floor((wy - gt.origin[1]) / res).astype(int)
    gc = np.floor((wx - gt.origin[0]) / res).astype(int)
    ok = (gr >= 0) & (gr < grid.shape[0]) & (gc >= 0) & (gc < grid.shape[1])
    slam[ok] = known[gr[ok], gc[ok]]
    cov, _ = coverage(gt, region, SlamSnapshot(slam, res, sorigin), (x, y, yaw))
    assert cov > 0.97

    empty = SlamSnapshot(np.full((size, size), -1, dtype=np.int16), res, sorigin)
    assert coverage(gt, region, empty, (x, y, yaw))[0] == 0.0


def test_spawn_is_deterministic_and_clear():
    grid, origin = rasterize(LAYOUTS["office"]())
    a = sample_spawn(grid, origin, seed=7)
    b = sample_spawn(grid, origin, seed=7)
    assert a == b
    r = int((a[1] - origin[1]) / 0.05)
    c = int((a[0] - origin[0]) / 0.05)
    assert grid[r - 10 : r + 11, c - 10 : c + 11].max() == 0  # 0.5 m all clear
