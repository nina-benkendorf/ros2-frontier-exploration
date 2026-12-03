"""Clean a SLAM map of a real building into a closed, simulatable floor plan.

A map built from a real laser log is noisy: walls have gaps, people leave
speckle, beams through windows and open doors map thin fans of "free" space
outside the building, and the map is rotated arbitrarily. This module turns it
into

* a ground-truth grid (0 free, 100 occupied, -1 outside), and
* a set of axis-aligned boxes that reproduce exactly the occupied cells next
  to free space,

so the Gazebo world and the referee's ground truth agree cell for cell.

Steps: align the dominant wall direction with the axes, drop small occupied
blobs, close small wall gaps, keep the largest free region (after removing
thin ray fans), fill small unknown holes inside it, then wall the region in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..scoring import GroundTruth


@dataclass
class CleanParams:
    min_obstacle_cells: int = 12  # occupied blobs smaller than this (0.03 m²) are speckle
    wall_gap_cells: int = 1  # close wall gaps up to 2 cells (0.1 m)
    fan_radius_cells: int = 5  # free space a 0.25 m-radius disc cannot enter is dropped
    smooth_cells: int = 2  # close notches in the outline up to ~0.2 m
    hole_fill_m2: float = 0.6  # unknown holes inside the building smaller than this become free
    wall_cells: int = 3  # wall thickness drawn around the free region (0.15 m)
    max_box_depth_cells: int = 8  # boxes may extend this far from free space
    margin_cells: int = 10


@dataclass
class ImportedMap:
    grid: np.ndarray  # int16, row 0 = min y
    origin: tuple[float, float]
    resolution: float
    boxes: list[tuple[float, float, float, float]]  # x0, y0, x1, y1 in metres
    rotation_deg: float


def dominant_angle(occupied: np.ndarray, resolution: float, step_deg: float = 0.5) -> float:
    """Rotation (degrees, in [-45, 45)) that best aligns walls with the axes.

    Rotating the occupied cells by the right angle makes their x and y
    histograms sharply peaked; the score is the sum of squared bin counts.
    """
    rows, cols = np.nonzero(occupied)
    pts = np.stack([cols, rows], axis=1).astype(float) * resolution
    pts -= pts.mean(axis=0)
    best, best_score = 0.0, -1.0
    for deg in np.arange(-45.0, 45.0, step_deg):
        a = np.deg2rad(deg)
        c, s = np.cos(a), np.sin(a)
        x = c * pts[:, 0] - s * pts[:, 1]
        y = s * pts[:, 0] + c * pts[:, 1]
        score = sum(float((np.bincount(np.floor((v - v.min()) / resolution).astype(int)) ** 2).sum()) for v in (x, y))
        if score > best_score:
            best, best_score = float(deg), score
    return best


def _rotate(mask: np.ndarray, deg: float) -> np.ndarray:
    if deg == 0.0:
        return mask.copy()
    # ndimage.rotate turns counter-clockwise in (row, col) index space, which
    # is clockwise for row-0-at-bottom maps, so negate.
    return ndimage.rotate(mask.astype(np.float32), -deg, order=1, reshape=True, cval=0.0) > 0.5


def _disc(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius + radius


def clean(grid: np.ndarray, resolution: float, p: CleanParams = CleanParams(), rotation_deg: "float | None" = None
          ) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns ``(interior, occupied_hint, rotation_deg)`` on the rotated grid."""
    occ = grid == 100
    free = grid == 0
    deg = dominant_angle(occ, resolution) if rotation_deg is None else rotation_deg
    occ, free = _rotate(occ, deg), _rotate(free, deg)
    free &= ~occ

    # speckle and wall gaps
    labels, n = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, labels, index=np.arange(1, n + 1))
    occ = np.isin(labels, np.nonzero(sizes >= p.min_obstacle_cells)[0] + 1)
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=p.wall_gap_cells)
    blocked = ndimage.binary_dilation(occ)
    # Areas seen only by a few far-apart beams are a mesh of free and unknown
    # cells; fill the mesh so they are not mistaken for clutter.
    free = ndimage.binary_closing(free, structure=_disc(p.smooth_cells)) & ~blocked

    # Fans of free space (beams through windows or into rooms seen only
    # through a door) are spiky. An opening with a disc slightly larger than
    # the robot removes every spike the robot could not drive into anyway and
    # rounds the outline; the building is the largest component that remains.
    opened = ndimage.binary_opening(free, structure=_disc(p.fan_radius_cells))
    labels, n = ndimage.label(opened)
    if n == 0:
        raise ValueError("map has no free space")
    sizes = ndimage.sum(opened, labels, index=np.arange(1, n + 1))
    interior = labels == (int(np.argmax(sizes)) + 1)
    interior = ndimage.binary_closing(interior, structure=_disc(p.smooth_cells)) & ~blocked

    # small unknown or speckle holes enclosed by the interior become floor
    holes = ndimage.binary_fill_holes(interior) & ~interior
    labels, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(holes, labels, index=np.arange(1, n + 1)) * resolution**2
        small = np.isin(labels, np.nonzero(sizes < p.hole_fill_m2)[0] + 1)
        interior |= small & ~occ
    # one more pass so filling cannot create disconnected bits
    labels, n = ndimage.label(interior)
    sizes = ndimage.sum(interior, labels, index=np.arange(1, n + 1))
    interior = labels == (int(np.argmax(sizes)) + 1)
    return interior, occ, deg


def cover_with_boxes(required: np.ndarray, allowed: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedy cover of ``required`` cells with rectangles inside ``allowed``.

    Returns ``(r0, c0, r1, c1)`` with exclusive upper bounds. For every
    uncovered required cell (row-major) two candidates are grown, right-then-
    down and down-then-right, and the one covering more uncovered cells wins.
    """
    todo = required.copy()
    h, w = required.shape
    boxes = []

    def grow(r: int, c: int, horizontal_first: bool) -> tuple[int, int, int, int]:
        if horizontal_first:
            c1 = c
            while c1 < w and allowed[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < h and allowed[r1, c:c1].all():
                r1 += 1
        else:
            r1 = r
            while r1 < h and allowed[r1, c]:
                r1 += 1
            c1 = c + 1
            while c1 < w and allowed[r:r1, c1].all():
                c1 += 1
        return r, c, r1, c1

    for r, c in zip(*np.nonzero(required)):
        if not todo[r, c]:
            continue
        options = [grow(r, c, True), grow(r, c, False)]
        box = max(options, key=lambda b: int(todo[b[0]:b[2], b[1]:b[3]].sum()))
        todo[box[0]:box[2], box[1]:box[3]] = False
        boxes.append(box)
    return boxes


def import_map(gt: GroundTruth, p: CleanParams = CleanParams(), rotation_deg: "float | None" = None) -> ImportedMap:
    interior, _occ, deg = clean(gt.grid, gt.resolution, p, rotation_deg)
    rows, cols = np.nonzero(interior)
    pad = p.wall_cells + p.max_box_depth_cells + p.margin_cells
    r0, r1 = rows.min() - pad, rows.max() + 1 + pad
    c0, c1 = cols.min() - pad, cols.max() + 1 + pad
    interior = np.pad(interior, pad)[r0 + pad : r1 + pad, c0 + pad : c1 + pad]

    ring = ndimage.binary_dilation(interior, structure=np.ones((3, 3)), iterations=p.wall_cells) & ~interior
    allowed = ndimage.binary_dilation(interior, structure=np.ones((3, 3)), iterations=p.max_box_depth_cells) & ~interior
    cells = cover_with_boxes(ring, allowed)

    grid = np.full(interior.shape, -1, dtype=np.int16)
    for br0, bc0, br1, bc1 in cells:
        grid[br0:br1, bc0:bc1] = 100
    grid[interior] = 0

    res = gt.resolution
    # place the building so its free space starts at (0, 0), like the generated worlds
    origin = (round(-pad * res, 3), round(-pad * res, 3))
    boxes = [
        (origin[0] + bc0 * res, origin[1] + br0 * res, origin[0] + bc1 * res, origin[1] + br1 * res)
        for br0, bc0, br1, bc1 in cells
    ]
    return ImportedMap(grid, origin, res, boxes, deg)
