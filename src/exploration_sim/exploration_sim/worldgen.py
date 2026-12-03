"""Procedural indoor floor plans -> Gazebo SDF worlds + ground-truth occupancy maps.

Layouts are described as axis-aligned wall rectangles, which makes the
Gazebo world compact (one box per wall segment) and lets the exact same
geometry be rasterised into the ground-truth map used for scoring.

Three generators are provided:

* ``bsp``        recursive binary space partitioning into rooms, one door per
                 split, so every room is reachable
* ``office``     a central corridor with rooms on both sides
* ``warehouse``  an open hall with shelving rows and a walled-off office

Everything is deterministic for a given seed.

In addition, ``REAL_WORLDS`` are built from SLAM maps of real buildings
(``real_maps/``, made from public laser logs by ``scripts/build_real_maps.sh``)
via :mod:`exploration_sim.realmaps.import_map`.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WALL_T = 0.15  # wall thickness [m]
WALL_H = 1.0  # wall height [m]
DOOR_W = 1.0  # door opening [m]


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class Layout:
    name: str
    width: float
    height: float
    walls: list[Rect] = field(default_factory=list)
    obstacles: list[Rect] = field(default_factory=list)
    # Imported maps carry their exact ground truth (free space is not simply
    # "everything inside the bounding box").
    grid: "np.ndarray | None" = None
    origin: tuple[float, float] = (0.0, 0.0)

    def all_boxes(self) -> list[Rect]:
        return self.walls + self.obstacles


# ----------------------------------------------------------------- helpers
def _outer_walls(w: float, h: float) -> list[Rect]:
    t = WALL_T
    return [Rect(0, 0, w, t), Rect(0, h - t, w, h), Rect(0, 0, t, h), Rect(w - t, 0, w, h)]


def _wall_with_doors(horizontal: bool, fixed: float, a: float, b: float, doors: list[float]) -> list[Rect]:
    """A wall from ``a`` to ``b`` along its axis with door openings centred at ``doors``."""
    t = WALL_T / 2
    cuts = sorted((d - DOOR_W / 2, d + DOOR_W / 2) for d in doors)
    segments, start = [], a
    for c0, c1 in cuts:
        if c0 > start:
            segments.append((start, c0))
        start = max(start, c1)
    if start < b:
        segments.append((start, b))
    out = []
    for s0, s1 in segments:
        if s1 - s0 < 0.05:
            continue
        out.append(Rect(s0, fixed - t, s1, fixed + t) if horizontal else Rect(fixed - t, s0, fixed + t, s1))
    return out


# --------------------------------------------------------------------- BSP
def bsp_layout(name: str, width: float, height: float, seed: int, min_room: float = 2.4) -> Layout:
    rng = random.Random(seed)
    layout = Layout(name, width, height, _outer_walls(width, height))
    # Doors on a region's boundary, as (horizontal, fixed_coord, centre) so a
    # child split never lands inside an existing door opening.
    doors: list[tuple[bool, float, float]] = []

    def blocked(horizontal_split: bool, pos: float, region: Rect) -> bool:
        for d_horizontal, fixed, centre in doors:
            if d_horizontal == horizontal_split:
                continue
            # A vertical split at x=pos hits a horizontal wall's door if pos is
            # inside the opening (and the door lies on this region's edge).
            on_edge = (
                (fixed in (region.y0, region.y1)) if d_horizontal else (fixed in (region.x0, region.x1))
            )
            if on_edge and abs(pos - centre) < DOOR_W / 2 + WALL_T + 0.1:
                return True
        return False

    def split(region: Rect, depth: int) -> None:
        can_v = region.w >= 2 * min_room
        can_h = region.h >= 2 * min_room
        if not (can_v or can_h) or (depth > 1 and rng.random() < 0.15):
            return
        vertical = can_v and (not can_h or region.w > region.h or (region.w == region.h and rng.random() < 0.5))
        lo, hi = (region.x0, region.x1) if vertical else (region.y0, region.y1)
        positions = [p for p in np.arange(lo + min_room, hi - min_room + 1e-6, 0.1)]
        rng.shuffle(positions)
        pos = next((float(round(p, 2)) for p in positions if not blocked(not vertical, p, region)), None)
        if pos is None:
            return
        a, b = (region.y0, region.y1) if vertical else (region.x0, region.x1)
        door = round(rng.uniform(a + DOOR_W / 2 + 0.3, b - DOOR_W / 2 - 0.3), 2)
        layout.walls.extend(_wall_with_doors(not vertical, pos, a, b, [door]))
        doors.append((not vertical, pos, door))
        if vertical:
            split(Rect(region.x0, region.y0, pos, region.y1), depth + 1)
            split(Rect(pos, region.y0, region.x1, region.y1), depth + 1)
        else:
            split(Rect(region.x0, region.y0, region.x1, pos), depth + 1)
            split(Rect(region.x0, pos, region.x1, region.y1), depth + 1)

    split(Rect(0, 0, width, height), 0)
    _add_furniture(layout, rng, count=int(width * height / 18))
    return layout


def _add_furniture(layout: Layout, rng: random.Random, count: int) -> None:
    """Small box obstacles that keep a wide clearance from walls and doors."""
    attempts = 0
    while count > 0 and attempts < 500:
        attempts += 1
        w, h = rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8)
        x, y = rng.uniform(1.2, layout.width - 1.2 - w), rng.uniform(1.2, layout.height - 1.2 - h)
        cand = Rect(x, y, x + w, y + h)
        margin = 1.1
        if any(
            cand.x0 - margin < r.x1 and r.x0 < cand.x1 + margin and cand.y0 - margin < r.y1 and r.y0 < cand.y1 + margin
            for r in layout.all_boxes()
        ):
            continue
        layout.obstacles.append(cand)
        count -= 1


# ------------------------------------------------------------------ office
def office_layout(name: str, seed: int) -> Layout:
    rng = random.Random(seed)
    width, height = 20.0, 11.0
    layout = Layout(name, width, height, _outer_walls(width, height))
    corridor_lo, corridor_hi = 4.4, 6.6
    edges = [0.0]
    while edges[-1] < width - 3.0:
        edges.append(round(min(width, edges[-1] + rng.choice([3.0, 3.5, 4.0, 5.0])), 2))
    edges[-1] = width
    # corridor walls, with one door per room on each side
    south_doors = [round((a + b) / 2 + rng.uniform(-0.6, 0.6), 2) for a, b in zip(edges, edges[1:])]
    north_doors = [round((a + b) / 2 + rng.uniform(-0.6, 0.6), 2) for a, b in zip(edges, edges[1:])]
    layout.walls += _wall_with_doors(True, corridor_lo, 0, width, south_doors)
    layout.walls += _wall_with_doors(True, corridor_hi, 0, width, north_doors)
    for x in edges[1:-1]:
        layout.walls += _wall_with_doors(False, x, 0, corridor_lo, [])
        layout.walls += _wall_with_doors(False, x, corridor_hi, height, [])
    # a desk island in some rooms
    for a, b in zip(edges, edges[1:]):
        for y_lo, y_hi in ((0.0, corridor_lo), (corridor_hi, height)):
            if rng.random() < 0.6 and b - a >= 3.5:
                cx, cy = (a + b) / 2, (y_lo + y_hi) / 2
                layout.obstacles.append(Rect(cx - 0.5, cy - 0.3, cx + 0.5, cy + 0.3))
    return layout


# --------------------------------------------------------------- warehouse
def warehouse_layout(name: str, seed: int) -> Layout:
    rng = random.Random(seed)
    width, height = 18.0, 13.0
    layout = Layout(name, width, height, _outer_walls(width, height))
    # office in the north-west corner
    layout.walls += _wall_with_doors(True, 9.0, 0, 5.0, [2.5])
    layout.walls += _wall_with_doors(False, 5.0, 9.0, height, [])
    # shelving rows with cross-aisles
    x = 7.0
    while x < width - 1.5:
        y = 1.6
        while y < height - 2.0:
            length = rng.choice([2.5, 3.0, 3.5])
            top = min(y + length, height - 1.6)
            if top - y > 1.0:
                layout.obstacles.append(Rect(x, y, x + 0.6, top))
            y = top + 1.4
        x += 2.4
    layout.obstacles.append(Rect(1.5, 2.0, 3.0, 3.0))  # pallet stack
    return layout


LAYOUTS = {
    "apartment": lambda: bsp_layout("apartment", 11.0, 8.0, seed=4, min_room=2.6),
    "office": lambda: office_layout("office", seed=11),
    "warehouse": lambda: warehouse_layout("warehouse", seed=5),
    "rooms": lambda: bsp_layout("rooms", 15.0, 13.0, seed=21, min_room=2.4),
}

# Real buildings: name -> SLAM map (relative to the package directory).
REAL_WORLDS = {
    "intel": "real_maps/intel_slam.yaml",  # Intel Research Lab, Seattle
    "fr079": "real_maps/fr079_slam.yaml",  # University of Freiburg, building 079
}


def real_layout(name: str, package_dir: Path) -> Layout:
    from .realmaps.import_map import import_map
    from .scoring import GroundTruth

    imported = import_map(GroundTruth.load(package_dir / REAL_WORLDS[name]))
    h, w = imported.grid.shape
    layout = Layout(name, w * imported.resolution, h * imported.resolution,
                    walls=[Rect(*b) for b in imported.boxes], grid=imported.grid, origin=imported.origin)
    return layout


# ------------------------------------------------------------ rasterising
RESOLUTION = 0.05
MARGIN = 0.5


def rasterize(layout: Layout, resolution: float = RESOLUTION) -> tuple[np.ndarray, tuple[float, float]]:
    """Occupancy array (row 0 = min y): 0 free, 100 occupied, -1 outside."""
    if layout.grid is not None:
        return layout.grid, layout.origin
    ox, oy = -MARGIN, -MARGIN
    w = int(np.ceil((layout.width + 2 * MARGIN) / resolution))
    h = int(np.ceil((layout.height + 2 * MARGIN) / resolution))
    xs = ox + (np.arange(w) + 0.5) * resolution
    ys = oy + (np.arange(h) + 0.5) * resolution
    X, Y = np.meshgrid(xs, ys)
    grid = np.full((h, w), -1, dtype=np.int16)
    inside = (X >= 0) & (X <= layout.width) & (Y >= 0) & (Y <= layout.height)
    grid[inside] = 0
    for r in layout.all_boxes():
        grid[(X >= r.x0) & (X <= r.x1) & (Y >= r.y0) & (Y <= r.y1)] = 100
    return grid, (ox, oy)


def write_map(grid: np.ndarray, origin: tuple[float, float], path_stem: Path, resolution: float = RESOLUTION) -> None:
    """Write ``<stem>.pgm`` + ``<stem>.yaml`` in map_server format."""
    img = np.where(grid == 100, 0, np.where(grid == 0, 254, 205)).astype(np.uint8)[::-1]
    h, w = img.shape
    with open(path_stem.with_suffix(".pgm"), "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())
    path_stem.with_suffix(".yaml").write_text(
        f"image: {path_stem.name}.pgm\nmode: trinary\nresolution: {resolution}\n"
        f"origin: [{origin[0]}, {origin[1]}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )


# ----------------------------------------------------------------- SDF out
_WORLD_TEMPLATE = """<?xml version="1.0"?>
<!-- Generated by exploration_sim/worldgen.py ({name}). Do not edit by hand. -->
<sdf version="1.9">
  <world name="{name}">
    <physics name="fast" type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.3 0.2 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.75 0.75 0.72 1</ambient><diffuse>0.75 0.75 0.72 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="building">
      <static>true</static>
{links}
    </model>
  </world>
</sdf>
"""

_BOX_LINK = """      <link name="{name}">
        <pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>
        <collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>
          <material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material></visual>
      </link>"""


_BOX_SHAPES = """        <collision name="c{i}"><pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>
        <visual name="v{i}"><pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry><material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material></visual>"""


def _single_link_sdf(layout: Layout) -> str:
    """All walls as shapes of one static link: imported maps have thousands of
    boxes, and one link keeps Gazebo's entity count and load time small."""
    shapes = [
        _BOX_SHAPES.format(i=i, cx=(r.x0 + r.x1) / 2, cy=(r.y0 + r.y1) / 2, cz=WALL_H / 2,
                           sx=r.w, sy=r.h, sz=WALL_H, rgb="0.85 0.85 0.88")
        for i, r in enumerate(layout.all_boxes())
    ]
    link = '      <link name="walls">\n' + "\n".join(shapes) + "\n      </link>"
    return _WORLD_TEMPLATE.format(name=layout.name, links=link)


def to_sdf(layout: Layout) -> str:
    if layout.grid is not None:
        return _single_link_sdf(layout)
    links = []
    for kind, boxes, height, rgb in (
        ("wall", layout.walls, WALL_H, "0.85 0.85 0.88"),
        ("obstacle", layout.obstacles, 0.6, "0.55 0.38 0.22"),
    ):
        for i, r in enumerate(boxes):
            links.append(
                _BOX_LINK.format(
                    name=f"{kind}_{i}", cx=(r.x0 + r.x1) / 2, cy=(r.y0 + r.y1) / 2, cz=height / 2,
                    sx=r.w, sy=r.h, sz=height, rgb=rgb,
                )
            )
    return _WORLD_TEMPLATE.format(name=layout.name, links="\n".join(links))


# ----------------------------------------------------------------- spawning
def sample_spawn(grid: np.ndarray, origin: tuple[float, float], seed: int, clearance_m: float = 0.6,
                 resolution: float = RESOLUTION) -> tuple[float, float, float]:
    """Deterministic random spawn pose with ``clearance_m`` free space around it."""
    from scipy import ndimage

    clearance = ndimage.distance_transform_edt(grid == 0) * resolution
    rows, cols = np.nonzero(clearance >= clearance_m)
    if rows.size == 0:
        raise RuntimeError("no valid spawn location")
    rng = np.random.default_rng(seed)
    k = int(rng.integers(rows.size))
    x = origin[0] + (cols[k] + 0.5) * resolution
    y = origin[1] + (rows[k] + 0.5) * resolution
    yaw = float(rng.uniform(-np.pi, np.pi))
    return round(float(x), 3), round(float(y), 3), round(yaw, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="package directory (writes worlds/ and maps/)")
    parser.add_argument("--only", nargs="*", default=None, help="subset of layouts")
    args = parser.parse_args()
    (args.out / "worlds").mkdir(parents=True, exist_ok=True)
    (args.out / "maps").mkdir(parents=True, exist_ok=True)
    factories = dict(LAYOUTS)
    for name, rel in REAL_WORLDS.items():
        if (args.out / rel).exists():
            factories[name] = lambda name=name: real_layout(name, args.out)
        else:
            print(f"{name}: skipped, {rel} not built (scripts/build_real_maps.sh)")
    for name, factory in factories.items():
        if args.only and name not in args.only:
            continue
        layout = factory()
        (args.out / "worlds" / f"{name}.sdf").write_text(to_sdf(layout))
        grid, origin = rasterize(layout)
        write_map(grid, origin, args.out / "maps" / name)
        print(f"{name}: {len(layout.walls)} walls, {len(layout.obstacles)} obstacles, "
              f"{(grid == 0).sum() * RESOLUTION**2:.1f} m2 free")


if __name__ == "__main__":
    main()
