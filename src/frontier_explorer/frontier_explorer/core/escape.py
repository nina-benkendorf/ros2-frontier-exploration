"""Laser-checked escape moves for a robot wedged next to a wall.

Nav2 checks every move against its costmap. When the robot's footprint already
touches an occupied cell there (the costmap is 5 cm cells, the real gap can be
1 cm), Nav2 refuses every path, back-up and forward move, and the robot never
moves again. Seen twice on the Intel map, both at the same doorway.

This module works on the raw laser points instead of the costmap. It picks a
small move (straight or a turn in place, since the robot has differential
drive) that

* never brings the footprint closer to any laser point than it already is
  (or than ``min_clearance_m``, whichever is smaller) along the whole move, and
* leaves the robot freer at the end.

It also decides when a failed goal is the robot's fault rather than the
goal's (``is_wedged``), and limits how often that excuse may be used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Motion:
    kind: str       # "drive" (metres, + forward) or "turn" (radians, + left)
    amount: float

    def __str__(self) -> str:
        if self.kind == "drive":
            return f"drive {self.amount:+.2f} m"
        return f"turn {math.degrees(self.amount):+.0f} deg"


@dataclass
class EscapeConfig:
    # Footprint as in nav2.yaml (1 cm larger than the chassis on every side).
    half_length_m: float = 0.19
    half_width_m: float = 0.15
    laser_x_m: float = 0.08            # lidar position in base_link
    # No move may bring the footprint closer to a laser point than this
    # (or than it already is, if that is less).
    min_clearance_m: float = 0.005
    # Free again: footprint gap and distance from the robot centre that
    # Nav2's costmaps accept (global costmap robot_radius is 0.25 m).
    target_clearance_m: float = 0.05
    target_centre_m: float = 0.28
    # Below this footprint gap a failed goal is blamed on the robot.
    wedged_clearance_m: float = 0.05
    drives_m: tuple[float, ...] = (0.05, 0.10, 0.20)
    turns_deg: tuple[float, ...] = (10.0, 20.0, 35.0)
    sweep_step_m: float = 0.01
    sweep_step_deg: float = 2.0
    min_improvement_m: float = 0.005
    near_m: float = 1.0                # points further away cannot matter


def scan_to_points(
    ranges, angle_min: float, angle_increment: float, range_min: float, range_max: float,
    laser_x_m: float = 0.0,
) -> np.ndarray:
    """Valid laser returns as (N, 2) points in the robot frame (base_link)."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(r.size)
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    r, a = r[ok], a[ok]
    return np.column_stack((laser_x_m + r * np.cos(a), r * np.sin(a)))


def _in_pose_frame(points: np.ndarray, pose: tuple[float, float, float]) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy))


def footprint_clearance(points: np.ndarray, pose, half_length: float, half_width: float) -> float:
    """Smallest gap between the rectangular footprint at ``pose`` and any point.

    Negative when a point lies inside the footprint.
    """
    if points.size == 0:
        return math.inf
    local = _in_pose_frame(points, pose)
    dx = np.abs(local[:, 0]) - half_length
    dy = np.abs(local[:, 1]) - half_width
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.maximum(dx, dy)
    d = np.where((dx > 0) | (dy > 0), outside, inside)
    return float(d.min())


def centre_distance(points: np.ndarray, pose) -> float:
    if points.size == 0:
        return math.inf
    return float(np.hypot(points[:, 0] - pose[0], points[:, 1] - pose[1]).min())


class EscapePlanner:
    def __init__(self, config: "EscapeConfig | None" = None):
        self.config = config or EscapeConfig()

    def points_from_scan(self, ranges, angle_min, angle_increment, range_min, range_max) -> np.ndarray:
        pts = scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, self.config.laser_x_m)
        return pts[np.hypot(pts[:, 0], pts[:, 1]) <= self.config.near_m]

    def clearance(self, points: np.ndarray, pose=(0.0, 0.0, 0.0)) -> float:
        cfg = self.config
        return footprint_clearance(points, pose, cfg.half_length_m, cfg.half_width_m)

    def score(self, points: np.ndarray, pose=(0.0, 0.0, 0.0)) -> float:
        """>= 0 means free; the larger, the freer."""
        cfg = self.config
        return min(self.clearance(points, pose) - cfg.target_clearance_m,
                   centre_distance(points, pose) - cfg.target_centre_m)

    def is_free(self, points: np.ndarray) -> bool:
        return self.score(points) >= 0.0

    def is_wedged(self, points: np.ndarray) -> bool:
        """Footprint so close to an obstacle that Nav2 refuses to move."""
        return self.clearance(points) < self.config.wedged_clearance_m

    def motions(self) -> list[Motion]:
        cfg = self.config
        out = [Motion("drive", s * d) for d in cfg.drives_m for s in (1.0, -1.0)]
        out += [Motion("turn", s * math.radians(t)) for t in cfg.turns_deg for s in (1.0, -1.0)]
        return out

    def sweep(self, motion: Motion) -> list[tuple[float, float, float]]:
        """Poses along the motion, start excluded, end included."""
        cfg = self.config
        if motion.kind == "drive":
            n = max(1, math.ceil(abs(motion.amount) / cfg.sweep_step_m))
            return [(motion.amount * i / n, 0.0, 0.0) for i in range(1, n + 1)]
        n = max(1, math.ceil(abs(math.degrees(motion.amount)) / cfg.sweep_step_deg))
        return [(0.0, 0.0, motion.amount * i / n) for i in range(1, n + 1)]

    def best_motion(self, points: np.ndarray) -> "Motion | None":
        """The move that frees the robot with the least motion, else the one
        that improves the most. None if no move is laser-safe and helps."""
        cfg = self.config
        floor = min(cfg.min_clearance_m, self.clearance(points))
        now = self.score(points)
        freeing, improving = [], []
        for m in self.motions():
            poses = self.sweep(m)
            if min(self.clearance(points, p) for p in poses) < floor - 1e-9:
                continue
            end = self.score(points, poses[-1])
            if end < now + cfg.min_improvement_m:
                continue
            size = abs(m.amount) if m.kind == "drive" else abs(m.amount) * cfg.half_length_m
            (freeing if end >= 0.0 else improving).append((size, -end, m))
        if freeing:
            return min(freeing, key=lambda t: (t[0], t[1]))[2]
        if improving:
            return min(improving, key=lambda t: (t[1], t[0]))[2]
        return None


@dataclass
class WedgeExcuses:
    """Limits how often a failed goal may be blamed on the robot being wedged.

    Without limits a robot that never gets free would retry the same goals
    forever instead of blacklisting them.
    """
    per_spot: int = 6
    per_goal: int = 2
    spot_radius_m: float = 0.3
    goal_cell_m: float = 0.5
    _spots: list[list[float]] = field(default_factory=list)
    _goals: dict[tuple[int, int], int] = field(default_factory=dict)
    used: int = 0

    def allow(self, robot_xy: tuple[float, float], goal_xy: "tuple[float, float] | None" = None) -> bool:
        spot = next((s for s in self._spots
                     if math.hypot(s[0] - robot_xy[0], s[1] - robot_xy[1]) <= self.spot_radius_m), None)
        if spot is not None and spot[2] >= self.per_spot:
            return False
        key = None
        if goal_xy is not None:
            key = (round(goal_xy[0] / self.goal_cell_m), round(goal_xy[1] / self.goal_cell_m))
            if self._goals.get(key, 0) >= self.per_goal:
                return False
        if spot is None:
            spot = [robot_xy[0], robot_xy[1], 0]
            self._spots.append(spot)
        spot[2] += 1
        if key is not None:
            self._goals[key] = self._goals.get(key, 0) + 1
        self.used += 1
        return True
