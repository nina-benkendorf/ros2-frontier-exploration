"""Helpers shared by launch files."""

import os

from ament_index_python.packages import get_package_share_directory

from .scoring import GroundTruth
from .worldgen import sample_spawn


def spawn_pose(world: str, seed: int) -> tuple[float, float, float]:
    """Deterministic spawn pose for ``world`` and ``seed`` (same in sim and evaluator)."""
    share = get_package_share_directory("exploration_sim")
    gt = GroundTruth.load(os.path.join(share, "maps", f"{world}.yaml"))
    return sample_spawn(gt.grid, gt.origin, seed, resolution=gt.resolution)
