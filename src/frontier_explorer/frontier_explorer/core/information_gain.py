"""Expected information gain of a candidate viewpoint.

Gain is estimated as the area of currently-unknown cells a 360 degree laser
would see from the candidate, with rays stopping at the first occupied cell.
Unknown cells do not block rays (optimistic assumption), which is the
standard choice: it slightly overestimates gain for frontiers that open into
small closets, and the path-cost term keeps those from dominating.
"""

from __future__ import annotations

import numpy as np

from .grid import GridMap


class RayCaster:
    def __init__(self, max_range_m: float, resolution: float, num_rays: int = 72):
        self.max_range_m = float(max_range_m)
        self.resolution = float(resolution)
        steps = max(1, int(np.ceil(max_range_m / resolution)))
        angles = np.linspace(0.0, 2.0 * np.pi, num_rays, endpoint=False)
        radii = (np.arange(1, steps + 1) * resolution)[None, :]
        # (num_rays, steps) integer cell offsets along each ray.
        self._dr = np.rint(np.sin(angles)[:, None] * radii / resolution).astype(np.int64)
        self._dc = np.rint(np.cos(angles)[:, None] * radii / resolution).astype(np.int64)

    def visible_unknown(self, grid: GridMap, row: int, col: int) -> int:
        """Number of distinct unknown cells visible from ``(row, col)``."""
        rr = self._dr + row
        cc = self._dc + col
        inside = (rr >= 0) & (rr < grid.height) & (cc >= 0) & (cc < grid.width)
        rr_c = np.clip(rr, 0, grid.height - 1)
        cc_c = np.clip(cc, 0, grid.width - 1)
        values = grid.data[rr_c, cc_c]
        blocked = (values > grid.free_threshold) | ~inside
        # A cell is visible if no blocking cell precedes it on the same ray.
        visible = np.cumsum(blocked, axis=1) == 0
        hits = visible & (values < 0)
        if not hits.any():
            return 0
        flat = rr_c[hits] * grid.width + cc_c[hits]
        return int(np.unique(flat).size)

    def gain_m2(self, grid: GridMap, row: int, col: int) -> float:
        return self.visible_unknown(grid, row, col) * grid.resolution**2
