"""Frontier goal selection.

Each planning cycle:

1. Detect and cluster frontiers.
2. Build a path-cost field from the robot (``reachability``); frontier cells
   the robot cannot reach with its footprint are dropped immediately.
3. For every cluster, sample a few reachable viewpoint cells, estimate the
   unknown area each would reveal (``information_gain``), and keep the best.
4. Rank clusters by utility ``U = G * exp(-lambda * d) * h`` where ``G`` is
   expected gain [m^2], ``d`` the path cost [m] and ``h`` a mild bonus for
   continuing in the current heading (fewer reversals, less re-traversal of
   explored ground).

This is the classic gain/cost trade-off of Gonzalez-Banos & Latombe with a
travel-direction term, all computed on the CPU in well under 100 ms for
typical indoor maps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .blacklist import GoalBlacklist
from .frontiers import Frontier, find_frontiers, frontier_mask
from .grid import GridMap
from .information_gain import RayCaster
from .reachability import ReachabilityField, compute_reachability


@dataclass
class PlannerConfig:
    # Clearance a goal and the path to it must have. Can be larger than Nav2's
    # robot_radius so the robot is not sent through doors that are only just
    # wide enough: SLAM noise of a few cm then closes them in Nav2's costmap
    # behind the robot, and it is shut in (Intel seed 1, doorway with 0.25 m).
    robot_radius_m: float = 0.22
    # Used instead when no goal is reachable with robot_radius_m: the robot
    # stands in a narrow place, or everything left lies behind a narrow
    # passage. Then the robot may use passages Nav2 itself accepts.
    fallback_radius_m: "float | None" = None
    comfort_clearance_m: float = 0.5
    wall_penalty: float = 2.0
    min_frontier_length_m: float = 0.3
    gain_range_m: float = 4.0
    gain_rays: int = 72
    min_gain_m2: float = 0.4
    distance_decay: float = 0.15
    heading_weight: float = 0.35
    min_goal_distance_m: float = 0.5
    viewpoints_per_frontier: int = 6
    switch_margin: float = 1.4
    stale_goal_radius_m: float = 0.6


@dataclass
class Candidate:
    x: float
    y: float
    gain_m2: float
    path_cost_m: float
    utility: float
    frontier_size: int


@dataclass
class PlanResult:
    candidates: list[Candidate]
    frontiers: list[Frontier]
    reachability: ReachabilityField
    frontier_cells: np.ndarray = field(repr=False)
    unreachable_frontiers: int = 0
    radius_m: float = 0.0  # clearance the candidates were planned with

    @property
    def best(self) -> "Candidate | None":
        return self.candidates[0] if self.candidates else None


class ExplorationPlanner:
    def __init__(self, config: "PlannerConfig | None" = None):
        self.config = config or PlannerConfig()
        self._raycaster: "RayCaster | None" = None

    def _caster(self, resolution: float) -> RayCaster:
        if self._raycaster is None or not math.isclose(self._raycaster.resolution, resolution):
            self._raycaster = RayCaster(self.config.gain_range_m, resolution, self.config.gain_rays)
        return self._raycaster

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        grid: GridMap,
        robot_xy: tuple[float, float],
        robot_yaw: float,
        blacklist: "GoalBlacklist | None" = None,
        now: float = 0.0,
    ) -> PlanResult:
        cfg = self.config
        result = self._plan_with(cfg.robot_radius_m, grid, robot_xy, robot_yaw, blacklist, now)
        if (not result.candidates and cfg.fallback_radius_m is not None
                and cfg.fallback_radius_m < cfg.robot_radius_m):
            result = self._plan_with(cfg.fallback_radius_m, grid, robot_xy, robot_yaw, blacklist, now)
        return result

    def _plan_with(self, radius_m, grid, robot_xy, robot_yaw, blacklist, now) -> PlanResult:
        cfg = self.config
        reach = compute_reachability(
            grid,
            robot_xy,
            robot_radius_m=radius_m,
            comfort_clearance_m=cfg.comfort_clearance_m,
            wall_penalty=cfg.wall_penalty,
        )
        frontiers = find_frontiers(grid, cfg.min_frontier_length_m)
        caster = self._caster(grid.resolution)

        # A frontier cell itself is often too close to unknown space or a wall
        # to be a good stand-off point, so viewpoints are taken from reachable
        # cells within a small radius of the frontier.
        reach_mask = reach.reachable
        candidates: list[Candidate] = []
        unreachable = 0
        neighbourhood = max(1, int(round(radius_m / grid.resolution)) + 2)
        for frontier in frontiers:
            options = self._viewpoint_cells(frontier, reach_mask, neighbourhood)
            if options.size == 0:
                unreachable += 1
                continue
            best: "Candidate | None" = None
            for row, col in options:
                x, y = grid.cell_to_world(row, col)
                cost = float(reach.distance_m[row, col])
                if math.hypot(x - robot_xy[0], y - robot_xy[1]) < cfg.min_goal_distance_m:
                    continue
                if blacklist is not None and blacklist.is_blocked(x, y, now):
                    continue
                gain = caster.gain_m2(grid, int(row), int(col))
                if gain < cfg.min_gain_m2:
                    continue
                utility = self._utility(gain, cost, robot_xy, robot_yaw, (x, y))
                if best is None or utility > best.utility:
                    best = Candidate(x, y, gain, cost, utility, frontier.size)
            if best is not None:
                candidates.append(best)

        candidates.sort(key=lambda c: c.utility, reverse=True)
        return PlanResult(candidates, frontiers, reach, frontier_mask(grid), unreachable, radius_m)

    def _viewpoint_cells(self, frontier: Frontier, reachable: np.ndarray, radius: int) -> np.ndarray:
        """Up to ``viewpoints_per_frontier`` reachable cells near the frontier."""
        h, w = reachable.shape
        cells = frontier.cells
        stride = max(1, cells.shape[0] // self.config.viewpoints_per_frontier)
        anchors = cells[::stride][: self.config.viewpoints_per_frontier]
        chosen = []
        for r, c in anchors:
            r0, r1 = max(0, r - radius), min(h, r + radius + 1)
            c0, c1 = max(0, c - radius), min(w, c + radius + 1)
            window = reachable[r0:r1, c0:c1]
            if not window.any():
                continue
            rr, cc = np.nonzero(window)
            d2 = (rr + r0 - r) ** 2 + (cc + c0 - c) ** 2
            k = int(np.argmin(d2))
            chosen.append((rr[k] + r0, cc[k] + c0))
        if not chosen:
            return np.empty((0, 2), dtype=np.int64)
        return np.unique(np.asarray(chosen, dtype=np.int64), axis=0)

    def _utility(self, gain, cost, robot_xy, robot_yaw, goal_xy) -> float:
        cfg = self.config
        bearing = math.atan2(goal_xy[1] - robot_xy[1], goal_xy[0] - robot_xy[0])
        alignment = math.cos(bearing - robot_yaw)  # 1 ahead, -1 behind
        heading = 1.0 + cfg.heading_weight * 0.5 * (alignment - 1.0)  # in [1 - w, 1]
        return gain * math.exp(-cfg.distance_decay * cost) * heading

    # ------------------------------------------------------------- decisions
    def choose(
        self, result: PlanResult, current_goal: "tuple[float, float] | None"
    ) -> "Candidate | None":
        """Best candidate, with hysteresis in favour of the goal already pursued.

        Without hysteresis, two similar frontiers on opposite sides make the
        robot oscillate between them as small map updates flip their ranking.
        """
        best = result.best
        if best is None or current_goal is None:
            return best
        for cand in result.candidates:
            if math.hypot(cand.x - current_goal[0], cand.y - current_goal[1]) < 0.5:
                if best.utility < self.config.switch_margin * cand.utility:
                    return cand
                break
        return best

    def goal_is_stale(self, result: PlanResult, goal_xy: tuple[float, float]) -> bool:
        """True when no frontier remains near the goal (it was explored en route)."""
        grid = result.reachability.grid
        row, col = grid.world_to_cell(*goal_xy)
        r = max(1, int(np.ceil(self.config.stale_goal_radius_m / grid.resolution)))
        r0, r1 = max(0, row - r), min(grid.height, row + r + 1)
        c0, c1 = max(0, col - r), min(grid.width, col + r + 1)
        if r0 >= r1 or c0 >= c1:
            return True
        window = result.frontier_cells[r0:r1, c0:c1]
        if not window.any():
            return True
        # Ignore isolated speckle: require at least a short connected run.
        labels, n = ndimage.label(window, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())[1:] if n else np.array([])
        min_cells = max(1, int(np.ceil(self.config.min_frontier_length_m / grid.resolution)))
        return not (sizes >= min_cells).any()
