"""Reader for CARMEN ``.clf`` laser logs (as published by Radish / the Freiburg
SLAM benchmark).

Only the messages needed to rebuild a map are parsed:

``FLASER n r_1 .. r_n x y theta odom_x odom_y odom_theta ipc_ts host logger_ts``
    a front laser scan spanning 180 degrees (``n`` beams, first beam at -90 deg),
    with the laser pose and the odometry pose at scan time.

``PARAM robot_frontlaser_offset <m>``
    forward offset of the laser from the robot centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# Readings at or above this are "no return" (SICK LMS reports ~80 m).
NO_RETURN_M = 50.0


@dataclass
class LaserScan:
    stamp: float  # seconds (ipc timestamp)
    ranges: list[float]  # metres, math.inf for no return
    odom: tuple[float, float, float]  # x, y, theta of the robot at scan time

    @property
    def fov(self) -> float:
        return math.pi

    @property
    def angle_min(self) -> float:
        return -math.pi / 2

    @property
    def angle_increment(self) -> float:
        # A SICK LMS sweep has n + 1 readings over 180 deg; CARMEN logs keep the
        # first n, so beams are fov / n apart (the convention GMapping uses too).
        n = len(self.ranges)
        return self.fov / n if n else 0.0


@dataclass
class CarmenLog:
    scans: list[LaserScan]
    laser_offset_x: float

    @property
    def duration(self) -> float:
        return self.scans[-1].stamp - self.scans[0].stamp if self.scans else 0.0


def _parse_flaser(tokens: list[str]) -> LaserScan:
    n = int(tokens[1])
    ranges = [float(v) for v in tokens[2 : 2 + n]]
    ranges = [r if 0.0 < r < NO_RETURN_M else math.inf for r in ranges]
    rest = tokens[2 + n :]
    odom = (float(rest[3]), float(rest[4]), float(rest[5]))
    return LaserScan(stamp=float(rest[6]), ranges=ranges, odom=odom)


def iter_scans(lines: "Iterator[str]") -> Iterator[LaserScan]:
    for line in lines:
        if line.startswith("FLASER "):
            yield _parse_flaser(line.split())


def load(path: "str | Path") -> CarmenLog:
    scans: list[LaserScan] = []
    offset = 0.0
    with open(path) as f:
        for line in f:
            if line.startswith("FLASER "):
                scans.append(_parse_flaser(line.split()))
            elif line.startswith("PARAM robot_frontlaser_offset"):
                offset = float(line.split()[2])
    scans.sort(key=lambda s: s.stamp)
    return CarmenLog(scans, offset)
