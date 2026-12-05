"""Offline map reconstruction from a CARMEN log and benchmark relations.

Online SLAM on a replayed log depends on the machine: when slam_toolbox falls
behind it drops scans. On the Intel log it gave no consistent map with the
settings tried, even when few scans were dropped.
The Freiburg SLAM benchmark ships, next to each log, a ``.relations`` file of
manually verified relative poses between pairs of scans, many of them between
scans minutes apart (i.e. loop closures). This module builds a 2D pose graph

* one node per laser scan, initialised from odometry after correcting its
  systematic heading drift per metre (fitted to the short-range relations),
* odometry edges between consecutive scans,
* one edge per benchmark relation,

optimises it with Gauss-Newton (Huber-weighted relation edges), and renders an
occupancy grid from all scans at the optimised poses. The result is
deterministic and independent of CPU speed.

Relation format (one per line): ``t_i t_j x y z roll pitch yaw`` where
``(x, y, yaw)`` is the pose of scan ``t_j`` expressed in the frame of scan ``t_i``.

Usage::

    python3 -m exploration_sim.realmaps.posegraph LOG.clf LOG.relations OUT_STEM
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import carmen


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose(s) ``b`` expressed in the frame of pose(s) ``a`` (rows x, y, theta)."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
    return np.stack([c * dx + s * dy, -s * dx + c * dy, _wrap(b[:, 2] - a[:, 2])], axis=1)


@dataclass
class Edges:
    i: np.ndarray  # (m,) node index
    j: np.ndarray  # (m,) node index
    z: np.ndarray  # (m, 3) measured pose of j in frame of i
    sigma: np.ndarray  # (m, 3) standard deviations x, y, theta
    robust: np.ndarray  # (m,) bool, Huber-weighted


def odometry_edges(odom: np.ndarray) -> Edges:
    z = relative(odom[:-1], odom[1:])
    dist = np.hypot(z[:, 0], z[:, 1])
    sig_xy = 0.02 + 0.10 * dist
    sig_th = 0.01 + 0.10 * np.abs(z[:, 2]) + 0.05 * dist
    n = len(z)
    return Edges(
        i=np.arange(n), j=np.arange(1, n + 1), z=z,
        sigma=np.stack([sig_xy, sig_xy, sig_th], axis=1), robust=np.zeros(n, bool),
    )


def relation_edges(path: "str | Path", stamps: np.ndarray,
                   sigma_xy: float = 0.05, sigma_th: float = 0.02) -> Edges:
    data = np.loadtxt(path, ndmin=2)
    index = {round(t, 6): k for k, t in enumerate(stamps)}
    keep, ii, jj = [], [], []
    for row, (t1, t2) in enumerate(data[:, :2]):
        a, b = index.get(round(t1, 6)), index.get(round(t2, 6))
        if a is None or b is None or a == b:
            continue
        keep.append(row)
        ii.append(a)
        jj.append(b)
    d = data[keep]
    m = len(d)
    sig = np.tile([sigma_xy, sigma_xy, sigma_th], (m, 1))
    return Edges(np.array(ii), np.array(jj), d[:, [2, 3, 7]], sig, np.ones(m, bool))


def calibrate_odometry(odom: np.ndarray, rel: Edges, stamps: np.ndarray,
                       max_gap_s: float = 10.0) -> tuple[np.ndarray, float]:
    """Correct a heading drift proportional to the distance driven.

    Short-gap relations are compared with odometry; the yaw error is fitted as
    ``k * distance`` and every odometry increment gets ``k * step_length`` added
    to its yaw. The model is empirical and explains only part of the yaw error, but
    without it (~2 deg/m on the Intel log) Gauss-Newton converges to a local minimum that twists the trajectory by up to 64 deg between two
    consecutive scans. Returns the re-chained poses and ``k`` in rad/m.
    """
    short = np.abs(stamps[rel.j] - stamps[rel.i]) < max_gap_s
    travelled = np.r_[0.0, np.cumsum(np.hypot(*np.diff(odom[:, :2], axis=0).T))]
    i, j = rel.i[short], rel.j[short]
    dist = travelled[j] - travelled[i]
    err = _wrap(rel.z[short, 2] - relative(odom[i], odom[j])[:, 2])
    k = float(dist @ err / (dist @ dist)) if len(dist) else 0.0
    inc = relative(odom[:-1], odom[1:])
    inc[:, 2] += k * np.hypot(inc[:, 0], inc[:, 1])
    x = np.empty_like(odom)
    x[0] = odom[0]
    th = odom[0, 2] + np.r_[0.0, np.cumsum(inc[:, 2])]
    c, s = np.cos(th[:-1]), np.sin(th[:-1])
    x[1:, 0] = odom[0, 0] + np.cumsum(c * inc[:, 0] - s * inc[:, 1])
    x[1:, 1] = odom[0, 1] + np.cumsum(s * inc[:, 0] + c * inc[:, 1])
    x[:, 2] = _wrap(th)
    return x, k


def _concat(a: Edges, b: Edges) -> Edges:
    return Edges(*(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("i", "j", "z", "sigma", "robust")))


def optimize(x0: np.ndarray, edges: Edges, iterations: int = 50, huber_k: float = 3.0,
             tol: float = 1e-6, verbose: bool = False) -> np.ndarray:
    """Gauss-Newton on SE(2); node 0 is held fixed."""
    x = x0.copy()
    n = len(x)
    m = len(edges.i)
    i, j = edges.i, edges.j
    for it in range(iterations):
        ti, tj = x[i, :2], x[j, :2]
        th = x[i, 2]
        c, s = np.cos(th), np.sin(th)
        d = tj - ti
        pred = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
        r = np.empty((m, 3))
        r[:, :2] = pred - edges.z[:, :2]
        r[:, 2] = _wrap(x[j, 2] - th - edges.z[:, 2])
        w = 1.0 / edges.sigma  # sqrt information
        rw = r * w
        # Huber IRLS weight on robust edges, from the whitened error norm.
        norm = np.linalg.norm(rw, axis=1)
        hub = np.where(edges.robust & (norm > huber_k), huber_k / np.maximum(norm, 1e-12), 1.0)
        sw = w * np.sqrt(hub)[:, None]
        # Jacobian blocks: columns (xi, yi, thi, xj, yj, thj) for each of 3 residual rows.
        J = np.zeros((m, 3, 6))
        J[:, 0, 0], J[:, 0, 1] = -c, -s
        J[:, 1, 0], J[:, 1, 1] = s, -c
        J[:, 0, 2] = -s * d[:, 0] + c * d[:, 1]
        J[:, 1, 2] = -c * d[:, 0] - s * d[:, 1]
        J[:, 0, 3], J[:, 0, 4] = c, s
        J[:, 1, 3], J[:, 1, 4] = -s, c
        J[:, 2, 2], J[:, 2, 5] = -1.0, 1.0
        J *= sw[:, :, None]
        cols = np.concatenate([3 * i[:, None] + np.arange(3), 3 * j[:, None] + np.arange(3)], axis=1)
        rr = np.broadcast_to(np.arange(3 * m).reshape(m, 3)[:, :, None], (m, 3, 6))
        cc = np.broadcast_to(cols[:, None, :], (m, 3, 6))
        Js = sparse.csr_matrix((J.ravel(), (rr.ravel(), cc.ravel())), shape=(3 * m, 3 * n))
        b = (r * sw).ravel()
        H = (Js.T @ Js).tolil()
        g = Js.T @ b
        for k in range(3):  # anchor node 0
            H[k, k] += 1e9
        dx = spsolve(H.tocsc(), -g).reshape(n, 3)
        x += dx
        x[:, 2] = _wrap(x[:, 2])
        step = float(np.abs(dx).max())
        if verbose:
            chi2 = float(np.sum((rw ** 2).sum(axis=1) * hub))
            print(f"  iter {it:2d}: chi2 {chi2:12.1f}  max step {step:.4f}  downweighted {(hub < 1).sum()}")
        if step < tol:
            break
    return x


def pose_errors(x: np.ndarray, edges: Edges) -> tuple[np.ndarray, np.ndarray]:
    e = relative(x[edges.i], x[edges.j]) - edges.z
    return np.hypot(e[:, 0], e[:, 1]), np.abs(_wrap(e[:, 2]))


def render(poses: np.ndarray, scans: list, resolution: float = 0.05, max_range: float = 20.0,
           min_move_m: float = 0.05, min_turn_rad: float = 0.05, margin_m: float = 1.0,
           occ_ratio: float = 0.3, min_hits: int = 2):
    """Count beam endpoints (hits) and traversals (passes) per cell.

    Returns ``(grid, origin)`` with grid values 0 occupied, 254 free, 205 unknown,
    row 0 at the top (max y), as map_saver writes them.
    """
    use, last = [], None
    for k, p in enumerate(poses):
        if last is None or math.hypot(*(p[:2] - last[:2])) > min_move_m or abs(_wrap(p[2] - last[2])) > min_turn_rad:
            use.append(k)
            last = p
    beams = []  # (ox, oy, ranges, angles) per used scan
    pts_end = []
    for k in use:
        sc = scans[k]
        rng = np.asarray(sc.ranges, dtype=float)
        ang = sc.angle_min + sc.angle_increment * np.arange(len(rng)) + poses[k, 2]
        ok = np.isfinite(rng) & (rng < max_range)
        r, a = rng[ok], ang[ok]
        ox, oy = poses[k, 0], poses[k, 1]
        beams.append((ox, oy, r, a))
        pts_end.append(np.stack([ox + r * np.cos(a), oy + r * np.sin(a)], axis=1))
    ends = np.concatenate(pts_end)
    # Free samples lie between pose and endpoint, so ends + poses bound the grid.
    lo = np.minimum(ends.min(axis=0), poses[:, :2].min(axis=0)) - margin_m
    hi = np.maximum(ends.max(axis=0), poses[:, :2].max(axis=0)) + margin_m
    w, h = (np.ceil((hi - lo) / resolution).astype(int) + 1)

    def cell_index(px, py):
        return ((py - lo[1]) / resolution).astype(np.int64) * w + ((px - lo[0]) / resolution).astype(np.int64)

    hits = np.bincount(cell_index(ends[:, 0], ends[:, 1]), minlength=w * h)
    del pts_end, ends
    # Free-space samples run to billions of points on long logs, so count them in
    # bounded chunks instead of materialising them all (that OOM-killed an 8 GB machine).
    passes = np.zeros(w * h, np.int64)
    step = resolution * 0.5
    chunk, chunk_n, chunk_max = [], 0, 5_000_000
    for ox, oy, r, a in beams:
        # free samples along each beam, stopping one cell short of the endpoint
        nsteps = np.maximum(((r - resolution) / step).astype(int), 0)
        total = int(nsteps.sum())
        if total:
            beam = np.repeat(np.arange(len(r)), nsteps)
            within = np.arange(total) - np.repeat(np.cumsum(nsteps) - nsteps, nsteps)
            dist = within * step
            chunk.append(cell_index(ox + dist * np.cos(a[beam]), oy + dist * np.sin(a[beam])))
            chunk_n += total
        if chunk_n >= chunk_max:
            passes += np.bincount(np.concatenate(chunk), minlength=w * h)
            chunk, chunk_n = [], 0
    if chunk:
        passes += np.bincount(np.concatenate(chunk), minlength=w * h)
    hits, passes = hits.reshape(h, w), passes.reshape(h, w)
    # a cell visited by several samples of the same beam counts once per sample;
    # the ratio is only used as a threshold, so this bias is harmless
    total = hits + passes
    grid = np.full((h, w), 205, np.uint8)
    seen = total > 0
    ratio = np.where(seen, hits / np.maximum(total, 1), 0.0)
    grid[seen] = 254
    grid[(ratio >= occ_ratio) & (hits >= min_hits)] = 0
    return np.flipud(grid), (float(lo[0]), float(lo[1]))


def write_map(grid: np.ndarray, origin: tuple[float, float], stem: Path, resolution: float) -> None:
    stem = Path(stem)
    h, w = grid.shape
    with open(stem.with_suffix(".pgm"), "wb") as f:
        f.write(f"P5\n# CREATOR: exploration_sim posegraph {resolution:.3f} m/pix\n{w} {h}\n255\n".encode())
        f.write(grid.tobytes())
    stem.with_suffix(".yaml").write_text(
        f"image: {stem.name}.pgm\nmode: trinary\nresolution: {resolution:.3f}\n"
        f"origin: [{origin[0]:.3f}, {origin[1]:.3f}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )


def build(log_path: Path, relations_path: Path, out_stem: Path, resolution: float = 0.05,
          verbose: bool = True) -> dict:
    log = carmen.load(log_path)
    stamps = np.array([s.stamp for s in log.scans])
    odom = np.array([s.odom for s in log.scans], dtype=float)
    rel = relation_edges(relations_path, stamps)
    odom, k = calibrate_odometry(odom, rel, stamps)
    odo = odometry_edges(odom)
    edges = _concat(odo, rel)
    if verbose:
        print(f"{len(odom)} scans, {len(odo.i)} odometry edges, {len(rel.i)} relations")
        print(f"odometry heading drift corrected: {math.degrees(k):.2f} deg/m")
        t0, r0 = pose_errors(odom, rel)
        print(f"relation error at odometry poses: median {np.median(t0):.3f} m / {np.degrees(np.median(r0)):.2f} deg")
    poses = optimize(odom, edges, verbose=verbose)
    t, r = pose_errors(poses, rel)
    stats = {
        "relations": int(len(rel.i)),
        "median_trans_err_m": float(np.median(t)), "p95_trans_err_m": float(np.percentile(t, 95)),
        "median_rot_err_deg": float(np.degrees(np.median(r))), "p95_rot_err_deg": float(np.degrees(np.percentile(r, 95))),
    }
    if verbose:
        print("relation error after optimisation: " + ", ".join(f"{k} {v:.3f}" for k, v in stats.items()))
    grid, origin = render(poses, log.scans, resolution)
    write_map(grid, origin, out_stem, resolution)
    if verbose:
        print(f"wrote {Path(out_stem).with_suffix('.pgm')} ({grid.shape[1]} x {grid.shape[0]})")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log", type=Path)
    p.add_argument("relations", type=Path)
    p.add_argument("out_stem", type=Path, help="output path without extension")
    p.add_argument("--resolution", type=float, default=0.05)
    a = p.parse_args()
    build(a.log, a.relations, a.out_stem, a.resolution)


if __name__ == "__main__":
    main()
