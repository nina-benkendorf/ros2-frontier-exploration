"""Frontier detection and clustering.

A frontier cell is a known-free cell with at least one 4-connected unknown
neighbour. Frontier cells are grouped into 8-connected clusters, so a frontier
wrapping around a corner stays a single target. Tiny clusters are almost
always SLAM speckle (single unobserved cells between laser rays) rather than
real openings and are discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .grid import GridMap

_FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)
_EIGHT_CONNECTED = ndimage.generate_binary_structure(2, 2)


@dataclass
class Frontier:
    """One connected frontier cluster."""

    cells: np.ndarray  # (N, 2) int array of (row, col)
    centroid: tuple[float, float]  # world coordinates

    @property
    def size(self) -> int:
        return int(self.cells.shape[0])

    def length_m(self, resolution: float) -> float:
        return self.size * resolution


def frontier_mask(grid: GridMap) -> np.ndarray:
    """Boolean mask of frontier cells."""
    unknown_neighbour = ndimage.binary_dilation(grid.unknown, structure=_FOUR_CONNECTED)
    return grid.free & unknown_neighbour


def find_frontiers(grid: GridMap, min_length_m: float = 0.3) -> list[Frontier]:
    """Detect and cluster frontiers, dropping clusters shorter than ``min_length_m``."""
    mask = frontier_mask(grid)
    labels, count = ndimage.label(mask, structure=_EIGHT_CONNECTED)
    if count == 0:
        return []

    min_cells = max(1, int(np.ceil(min_length_m / grid.resolution)))
    rows, cols = np.nonzero(labels)
    ids = labels[rows, cols]
    order = np.argsort(ids, kind="stable")
    rows, cols, ids = rows[order], cols[order], ids[order]
    splits = np.flatnonzero(np.diff(ids)) + 1

    frontiers: list[Frontier] = []
    for r, c in zip(np.split(rows, splits), np.split(cols, splits)):
        if r.size < min_cells:
            continue
        cells = np.column_stack([r, c])
        cx, cy = grid.cell_to_world(r.mean(), c.mean())
        frontiers.append(Frontier(cells=cells, centroid=(float(cx), float(cy))))
    return frontiers
