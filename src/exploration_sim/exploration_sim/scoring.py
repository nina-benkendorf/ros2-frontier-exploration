"""Pure-numpy scoring helpers shared by the evaluator node and offline tools."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage


@dataclass
class GroundTruth:
    grid: np.ndarray  # int16, row 0 = min y; 0 free, 100 occupied, -1 unknown
    resolution: float
    origin: tuple[float, float]

    @classmethod
    def load(cls, yaml_path: "str | Path") -> "GroundTruth":
        yaml_path = Path(yaml_path)
        meta = yaml.safe_load(yaml_path.read_text())
        img = _read_pgm(yaml_path.parent / meta["image"])[::-1]
        occ = (255 - img.astype(np.float32)) / 255.0
        grid = np.full(img.shape, -1, dtype=np.int16)
        grid[occ > meta.get("occupied_thresh", 0.65)] = 100
        grid[occ < meta.get("free_thresh", 0.25)] = 0
        grid[img == 205] = -1  # conventional "unknown" grey in map_server files
        return cls(grid, float(meta["resolution"]), (float(meta["origin"][0]), float(meta["origin"][1])))

    def reachable_free(self, start_xy: tuple[float, float], robot_radius_m: float = 0.18) -> np.ndarray:
        """Free cells in the same connected region as ``start_xy``.

        Connectivity is computed on cells the robot centre can occupy, then
        grown back by the robot radius so floor next to walls (observable,
        but not drivable) still counts as part of the region to cover.
        """
        free = self.grid == 0
        clearance = ndimage.distance_transform_edt(free) * self.resolution
        drivable = clearance > robot_radius_m
        labels, _ = ndimage.label(drivable)
        r, c = self.world_to_cell(*start_xy)
        label = labels[r, c]
        if label == 0:
            # Spawn very close to a wall: use the nearest drivable component.
            dist, (ir, ic) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
            label = labels[ir[r, c], ic[r, c]]
        region = labels == label
        grow = int(math.ceil(robot_radius_m / self.resolution)) + 1
        region = ndimage.binary_dilation(region, iterations=grow) & free
        return region

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int((y - self.origin[1]) / self.resolution), int((x - self.origin[0]) / self.resolution))

    def cell_centres(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = np.nonzero(mask)
        return (self.origin[0] + (cols + 0.5) * self.resolution, self.origin[1] + (rows + 0.5) * self.resolution)


def _read_pgm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    tokens, idx = [], 0
    while len(tokens) < 4:
        while data[idx : idx + 1].isspace():
            idx += 1
        if data[idx : idx + 1] == b"#":
            idx = data.index(b"\n", idx) + 1
            continue
        end = idx
        while not data[end : end + 1].isspace():
            end += 1
        tokens.append(data[idx:end])
        idx = end
    idx += 1
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P5" or maxval > 255:
        raise ValueError(f"unsupported PGM {path}")
    return np.frombuffer(data[idx : idx + w * h], dtype=np.uint8).reshape(h, w)


@dataclass
class SlamSnapshot:
    data: np.ndarray  # int16 (H, W), -1/0..100, row 0 = min y in map frame
    resolution: float
    origin: tuple[float, float]


def coverage(gt: GroundTruth, region: np.ndarray, slam: SlamSnapshot,
             map_in_world: tuple[float, float, float]) -> tuple[float, np.ndarray]:
    """Fraction of ``region`` cells that the SLAM map marks as observed.

    ``map_in_world`` is the pose of the SLAM ``map`` frame origin in world
    coordinates (``x, y, yaw``); for a SLAM session started at the spawn pose
    this is the spawn pose itself. A cell counts as observed when the SLAM
    map has any known value there (free or occupied): a wall-adjacent cell
    that SLAM marks occupied due to inflation of the scan was still seen.
    """
    wx, wy = gt.cell_centres(region)
    mx, my, myaw = map_in_world
    dx, dy = wx - mx, wy - my
    c, s = math.cos(myaw), math.sin(myaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    cols = np.floor((lx - slam.origin[0]) / slam.resolution).astype(np.int64)
    rows = np.floor((ly - slam.origin[1]) / slam.resolution).astype(np.int64)
    h, w = slam.data.shape
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    seen = np.zeros(wx.shape, dtype=bool)
    seen[inside] = slam.data[rows[inside], cols[inside]] >= 0
    seen_mask = np.zeros_like(region)
    seen_mask[np.nonzero(region)] = seen
    total = int(region.sum())
    return (float(seen.sum()) / total if total else 0.0), seen_mask
