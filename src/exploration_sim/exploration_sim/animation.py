"""Render an exploration run as an animated GIF.

Frames are ``(elapsed_s, seen_mask, trajectory_length)`` snapshots recorded by
the evaluator; each frame shows the ground-truth plan, the area observed so
far and the driven path up to that moment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scoring import GroundTruth

_WALL = (0.15, 0.15, 0.18)
_OUTSIDE = (0.85, 0.85, 0.85)
_UNSEEN = (0.97, 0.97, 0.97)
_SEEN = (0.62, 0.85, 0.62)


@dataclass
class Frame:
    elapsed_s: float
    seen: np.ndarray  # bool, ground-truth grid shape
    trajectory_len: int
    coverage: float


def render_gif(gt: GroundTruth, region: np.ndarray, frames: list[Frame], trajectory: list[tuple[float, float]],
               home: tuple[float, float], path: "str | Path", title: str, fps: int = 8, max_px: int = 560) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    if not frames:
        return
    h, w = gt.grid.shape
    extent = [gt.origin[0], gt.origin[0] + w * gt.resolution, gt.origin[1], gt.origin[1] + h * gt.resolution]
    base = np.empty((h, w, 3))
    base[:] = _OUTSIDE
    base[region] = _UNSEEN
    base[gt.grid == 100] = _WALL
    traj = np.asarray(trajectory) if trajectory else np.zeros((0, 2))

    width_in = max_px / 100
    fig, ax = plt.subplots(figsize=(width_in, width_in * h / w + 0.45), dpi=100)
    ax.set_axis_off()
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.92)
    img = ax.imshow(base, origin="lower", extent=extent, interpolation="nearest")
    (line,) = ax.plot([], [], color="#1f4e9c", lw=1.4)
    (robot,) = ax.plot([], [], "o", color="#1f4e9c", ms=6)
    ax.plot(*home, "*", color="#d4a017", ms=13, mec="k")
    label = ax.set_title("", fontsize=10)

    def draw(i: int):
        f = frames[i]
        rgb = base.copy()
        rgb[f.seen] = _SEEN
        img.set_data(rgb)
        t = traj[: f.trajectory_len]
        line.set_data(t[:, 0], t[:, 1]) if len(t) else line.set_data([], [])
        robot.set_data(t[-1:, 0], t[-1:, 1]) if len(t) else robot.set_data([], [])
        label.set_text(f"{title}   t = {f.elapsed_s:4.0f} s   coverage {f.coverage:5.1%}")
        return img, line, robot, label

    # Hold the final frame for a moment.
    order = list(range(len(frames))) + [len(frames) - 1] * fps * 2
    anim = FuncAnimation(fig, lambda k: draw(order[k]), frames=len(order), blit=False)
    anim.save(str(path), writer=PillowWriter(fps=fps))
    plt.close(fig)
