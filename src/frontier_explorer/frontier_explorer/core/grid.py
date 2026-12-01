"""Occupancy grid wrapper with world/cell conversions and cell classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class CellState(IntEnum):
    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 100


@dataclass(frozen=True)
class GridMap:
    """A 2D occupancy grid in ROS ``nav_msgs/OccupancyGrid`` convention.

    ``data`` has shape ``(height, width)``; row index grows with +y and column
    index with +x. Values are ``-1`` (unknown) or occupancy probability in
    ``[0, 100]``. The grid origin is the world position of the lower-left
    corner of cell ``(0, 0)``; rotated origins are not supported (neither
    slam_toolbox nor map_server produce them).
    """

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    free_threshold: int = 25
    occupied_threshold: int = 65

    @classmethod
    def from_flat(
        cls,
        flat: "np.ndarray | list[int]",
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
    ) -> "GridMap":
        data = np.asarray(flat, dtype=np.int16).reshape(height, width)
        return cls(data, float(resolution), float(origin_x), float(origin_y))

    # ------------------------------------------------------------------ shape
    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    # ---------------------------------------------------------- classification
    @property
    def unknown(self) -> np.ndarray:
        return self.data < 0

    @property
    def free(self) -> np.ndarray:
        return (self.data >= 0) & (self.data <= self.free_threshold)

    @property
    def occupied(self) -> np.ndarray:
        # Anything that is neither clearly free nor unknown is treated as an
        # obstacle: being conservative here costs a little coverage but avoids
        # sending goals into half-observed clutter.
        return self.data > self.free_threshold

    # ------------------------------------------------------------- conversion
    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int(np.floor((x - self.origin_x) / self.resolution))
        row = int(np.floor((y - self.origin_y) / self.resolution))
        return row, col

    def cell_to_world(self, row: "int | np.ndarray", col: "int | np.ndarray"):
        x = self.origin_x + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(row) + 0.5) * self.resolution
        if np.ndim(x) == 0:
            return float(x), float(y)
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def contains_world(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.origin_x + margin <= x < self.origin_x + self.width * self.resolution - margin
            and self.origin_y + margin <= y < self.origin_y + self.height * self.resolution - margin
        )
