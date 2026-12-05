"""Coverage figure of a finished run, and the data needed to draw it again.

``save_coverage_data`` stores everything the figure shows in ``coverage_data.npz``,
so the figure can be redrawn later without repeating the run:

    python3 -m exploration_sim.coverage_plot results/intel_seed2
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

from .scoring import GroundTruth

OBSERVED = (0.62, 0.85, 0.62)
MISSED = (0.93, 0.45, 0.40)


def save_coverage_data(path: "str | Path", gt: GroundTruth, region: np.ndarray, seen: np.ndarray,
                       trajectory, home: tuple[float, float]) -> None:
    np.savez_compressed(
        path,
        grid=gt.grid,
        resolution=gt.resolution,
        origin=np.asarray(gt.origin, dtype=float),
        region=region,
        seen=seen,
        trajectory=np.asarray(trajectory, dtype=float).reshape(-1, 2),
        home=np.asarray(home[:2], dtype=float),
    )


def plot_coverage(path: "str | Path", gt: GroundTruth, region: np.ndarray, seen: np.ndarray,
                  trajectory, home: tuple[float, float], title: str) -> None:
    """Ground truth, observed/missed floor and trajectory; the legend sits above the map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    img = np.ones(gt.grid.shape + (3,))
    img[gt.grid == 100] = (0.15, 0.15, 0.18)
    img[gt.grid < 0] = (0.85, 0.85, 0.85)
    img[region & ~seen] = MISSED
    img[seen] = OBSERVED
    h, w = gt.grid.shape
    extent = [gt.origin[0], gt.origin[0] + w * gt.resolution, gt.origin[1], gt.origin[1] + h * gt.resolution]
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.8))
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    t = np.asarray(trajectory, dtype=float).reshape(-1, 2)
    if len(t):
        ax.plot(t[:, 0], t[:, 1], color="#1f4e9c", lw=1.2, label="trajectory")
        ax.plot(*t[-1], "o", color="#1f4e9c", ms=7, label="final pose")
    ax.plot(home[0], home[1], "*", color="#d4a017", ms=16, mec="k", label="home (spawn)")
    handles, _ = ax.get_legend_handles_labels()
    handles += [Patch(color=OBSERVED, label="observed"), Patch(color=MISSED, label="missed")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
              fontsize=8, frameon=False, handletextpad=0.4, columnspacing=1.2)
    ax.set_title(title, pad=30)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def title_for(report: dict) -> str:
    return (
        f"{report['world']} (seed {report['seed']}): coverage {report['coverage']:.1%}, "
        f"{report['elapsed_s']:.0f} s, home error {report['distance_to_home_m']:.2f} m"
    )


def redraw(results_dir: "str | Path") -> Path:
    """Draw ``coverage.png`` again from ``coverage_data.npz`` and ``report.yaml``."""
    results_dir = Path(results_dir)
    d = np.load(results_dir / "coverage_data.npz")
    gt = GroundTruth(d["grid"], float(d["resolution"]), tuple(d["origin"]))
    report = yaml.safe_load((results_dir / "report.yaml").read_text())
    out = results_dir / "coverage.png"
    plot_coverage(out, gt, d["region"], d["seen"], d["trajectory"], tuple(d["home"]), title_for(report))
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(redraw(arg))
