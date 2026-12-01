"""Path-distance field over the known-free part of the map.

Rather than asking the navigation stack to discover that a goal is
unreachable (an expensive failed action plus recovery behaviours), the
explorer computes a single-source shortest-path field from the robot each
planning cycle. Every candidate goal is then ranked by its true travel cost,
and unreachable candidates are discarded before anything is sent to Nav2. The
same field gives a path-based (not straight-line) estimate of the cost of
returning home.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph

from .grid import GridMap

_SQRT2 = float(np.sqrt(2.0))


@dataclass
class ReachabilityField:
    grid: GridMap
    traversable: np.ndarray  # bool (H, W)
    clearance_m: np.ndarray  # float (H, W): distance to nearest obstacle
    distance_m: np.ndarray  # float (H, W): path cost from source, inf if unreachable
    source_cell: "tuple[int, int] | None"

    def cost_at(self, row: int, col: int) -> float:
        if not self.grid.in_bounds(row, col):
            return float("inf")
        return float(self.distance_m[row, col])

    def cost_to_world(self, x: float, y: float, snap_radius_m: float = 0.3) -> float:
        """Path cost to a world point, snapping to the nearest reachable cell."""
        row, col = self.grid.world_to_cell(x, y)
        r = max(1, int(np.ceil(snap_radius_m / self.grid.resolution)))
        r0, r1 = max(0, row - r), min(self.grid.height, row + r + 1)
        c0, c1 = max(0, col - r), min(self.grid.width, col + r + 1)
        if r0 >= r1 or c0 >= c1:
            return float("inf")
        window = self.distance_m[r0:r1, c0:c1]
        finite = np.isfinite(window)
        if not finite.any():
            return float("inf")
        rr, cc = np.nonzero(finite)
        offset = np.hypot(rr + r0 - row, cc + c0 - col) * self.grid.resolution
        k = int(np.argmin(offset))
        if offset[k] > snap_radius_m:
            return float("inf")
        return float(window[rr[k], cc[k]] + offset[k])

    @property
    def reachable(self) -> np.ndarray:
        return np.isfinite(self.distance_m)


def traversability(grid: GridMap, robot_radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Cells where the robot footprint fits, and per-cell obstacle clearance.

    Unknown space is *not* treated as an obstacle for clearance purposes,
    otherwise the free cells right at a frontier (the ones we want to drive
    to) would always be rejected.
    """
    clearance = ndimage.distance_transform_edt(~grid.occupied) * grid.resolution
    return grid.free & (clearance > robot_radius_m), clearance


def _snap_to_traversable(traversable: np.ndarray, row: int, col: int, max_cells: int):
    if 0 <= row < traversable.shape[0] and 0 <= col < traversable.shape[1] and traversable[row, col]:
        return row, col
    r0, r1 = max(0, row - max_cells), min(traversable.shape[0], row + max_cells + 1)
    c0, c1 = max(0, col - max_cells), min(traversable.shape[1], col + max_cells + 1)
    window = traversable[r0:r1, c0:c1]
    if not window.any():
        return None
    rr, cc = np.nonzero(window)
    d2 = (rr + r0 - row) ** 2 + (cc + c0 - col) ** 2
    k = int(np.argmin(d2))
    return int(rr[k] + r0), int(cc[k] + c0)


def compute_reachability(
    grid: GridMap,
    source_xy: tuple[float, float],
    robot_radius_m: float = 0.2,
    comfort_clearance_m: float = 0.45,
    wall_penalty: float = 2.0,
    snap_radius_m: float = 0.5,
) -> ReachabilityField:
    """Dijkstra from ``source_xy`` over the 8-connected traversable grid.

    Edge costs are metric length multiplied by ``1 + wall_penalty * p`` where
    ``p`` rises linearly from 0 (at ``comfort_clearance_m``) to 1 (at the
    robot radius). This mirrors how an inflated costmap planner behaves, so
    ranking by this cost agrees with what Nav2 will actually drive.
    """
    traversable, clearance = traversability(grid, robot_radius_m)
    h, w = traversable.shape
    distance = np.full((h, w), np.inf)

    row, col = grid.world_to_cell(*source_xy)
    snap = _snap_to_traversable(
        traversable, row, col, max(1, int(np.ceil(snap_radius_m / grid.resolution)))
    )
    if snap is None:
        return ReachabilityField(grid, traversable, clearance, distance, None)

    span = max(comfort_clearance_m - robot_radius_m, 1e-6)
    proximity = np.clip((comfort_clearance_m - clearance) / span, 0.0, 1.0)
    cell_cost = (1.0 + wall_penalty * proximity) * grid.resolution

    index = np.full((h, w), -1, dtype=np.int64)
    n = int(traversable.sum())
    index[traversable] = np.arange(n)

    src_list, dst_list, wt_list = [], [], []
    for dr, dc, length in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, _SQRT2), (1, -1, _SQRT2)):
        # Pair every cell (r, c) with its neighbour (r + dr, c + dc).
        ra = slice(0, h - dr) if dr >= 0 else slice(-dr, h)
        rb = slice(dr, h) if dr >= 0 else slice(0, h + dr)
        ca = slice(0, w - dc) if dc >= 0 else slice(-dc, w)
        cb = slice(dc, w) if dc >= 0 else slice(0, w + dc)
        a = traversable[ra, ca]
        b = traversable[rb, cb]
        both = a & b
        if dr == 1 and dc != 0:
            # Forbid diagonal corner-cutting through an obstacle.
            both &= traversable[rb, ca] & traversable[ra, cb]
        ia = index[ra, ca][both]
        ib = index[rb, cb][both]
        weight = 0.5 * (cell_cost[ra, ca][both] + cell_cost[rb, cb][both]) * length
        src_list.append(ia)
        dst_list.append(ib)
        wt_list.append(weight)

    src = np.concatenate(src_list)
    dst = np.concatenate(dst_list)
    wt = np.concatenate(wt_list)
    graph = sparse.coo_matrix((wt, (src, dst)), shape=(n, n)).tocsr()
    dist_flat = csgraph.dijkstra(graph, directed=False, indices=int(index[snap]))
    distance[traversable] = dist_flat
    return ReachabilityField(grid, traversable, clearance, distance, snap)
