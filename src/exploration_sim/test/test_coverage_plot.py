from pathlib import Path

import numpy as np
import yaml

from exploration_sim.coverage_plot import plot_coverage, redraw, save_coverage_data, title_for
from exploration_sim.scoring import GroundTruth
from exploration_sim.worldgen import LAYOUTS, rasterize, sample_spawn


def test_plot_and_redraw(tmp_path: Path):
    grid, origin = rasterize(LAYOUTS["apartment"]())
    gt = GroundTruth(grid, 0.05, origin)
    x, y, _ = sample_spawn(grid, origin, seed=1)
    region = gt.reachable_free((x, y))
    seen = region.copy()
    seen[: seen.shape[0] // 2] = False
    traj = [(x + 0.1 * i, y) for i in range(20)]
    report = {"world": "apartment", "seed": 1, "coverage": 0.5, "elapsed_s": 100.0, "distance_to_home_m": 0.1}
    (tmp_path / "report.yaml").write_text(yaml.safe_dump(report))

    plot_coverage(tmp_path / "first.png", gt, region, seen, traj, (x, y), title_for(report))
    save_coverage_data(tmp_path / "coverage_data.npz", gt, region, seen, traj, (x, y))
    out = redraw(tmp_path)

    assert (tmp_path / "first.png").stat().st_size > 1000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    d = np.load(tmp_path / "coverage_data.npz")
    assert np.array_equal(d["seen"], seen) and np.array_equal(d["region"], region)
    assert np.allclose(d["trajectory"], traj)


def test_empty_trajectory(tmp_path: Path):
    grid, origin = rasterize(LAYOUTS["apartment"]())
    gt = GroundTruth(grid, 0.05, origin)
    x, y, _ = sample_spawn(grid, origin, seed=1)
    region = gt.reachable_free((x, y))
    save_coverage_data(tmp_path / "d.npz", gt, region, region, [], (x, y))
    assert np.load(tmp_path / "d.npz")["trajectory"].shape == (0, 2)
    plot_coverage(tmp_path / "e.png", gt, region, region, [], (x, y), "empty")
    assert (tmp_path / "e.png").exists()
