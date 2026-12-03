import math

import numpy as np
from scipy import ndimage

from exploration_sim.realmaps import carmen
from exploration_sim.realmaps.import_map import cover_with_boxes, dominant_angle, import_map
from exploration_sim.scoring import GroundTruth

RES = 0.05


def test_parse_flaser(tmp_path):
    log = tmp_path / "x.clf"
    log.write_text(
        "# CARMEN Logfile\n"
        "PARAM robot_frontlaser_offset -0.04 host 0\n"
        "ODOM 0 0 0 0 0 0 10.0 host 0\n"
        "FLASER 3 1.0 81.9 2.5 0.1 0.2 0.3 0.06 0.2 0.3 12.5 host 0\n"
        "FLASER 3 1.0 1.0 1.0 0 0 0 0 0 0 11.5 host 0\n"
    )
    parsed = carmen.load(log)
    assert parsed.laser_offset_x == -0.04
    assert [s.stamp for s in parsed.scans] == [11.5, 12.5]  # sorted by time
    scan = parsed.scans[1]
    assert scan.ranges[0] == 1.0 and math.isinf(scan.ranges[1])  # 81.9 m = no return
    assert scan.odom == (0.06, 0.2, 0.3)
    assert math.isclose(scan.angle_increment, math.pi / 3)
    assert parsed.duration == 1.0


def _synthetic_slam_map(rotation_deg: float) -> GroundTruth:
    """Two rooms joined by a door, walls 1 cell thick with gaps, speckle, a
    ray fan leaking through a 'window', unknown outside, then rotated."""
    g = np.full((200, 260), -1, dtype=np.int16)
    g[40:160, 40:220] = 0
    g[40, 40:220] = g[159, 40:220] = 100
    g[40:160, 40] = g[40:160, 219] = 100
    g[40:160, 130] = 100
    g[90:110, 130] = 0  # door, 1 m
    g[60, 70] = g[100, 180] = g[140, 90] = 100  # speckle (people)
    g[100, 40] = 0  # 1-cell gap in the wall
    g[159, 150:152] = 0  # window ...
    for k in range(1, 30):  # ... with a thin ray fan behind it
        g[159 + k, 150 : 152 + k // 10] = 0
    g[120:135, 160:175] = 100  # a cabinet
    # unknown blobs inside (unobserved corners)
    g[150:158, 45:50] = -1
    if rotation_deg:
        occ = ndimage.rotate((g == 100).astype(np.float32), rotation_deg, order=0, reshape=True) > 0.5
        free = ndimage.rotate((g == 0).astype(np.float32), rotation_deg, order=0, reshape=True) > 0.5
        g = np.full(occ.shape, -1, dtype=np.int16)
        g[free] = 0
        g[occ] = 100
    return GroundTruth(g, RES, (0.0, 0.0))


def test_dominant_angle_recovers_rotation():
    for deg in (0.0, 12.0, -20.0):
        gt = _synthetic_slam_map(deg)
        # rotating the map by +deg in index space needs -deg (in map convention) to undo
        assert abs(abs(dominant_angle(gt.grid == 100, RES)) - abs(deg)) <= 1.0


def test_import_closes_building_and_removes_noise():
    imported = import_map(_synthetic_slam_map(12.0))
    grid = imported.grid
    free = grid == 0
    labels, n = ndimage.label(free)
    assert n == 1  # one connected interior, window fan cut off
    area = free.sum() * RES**2
    assert 45.0 < area < 55.0  # 9 m x 6 m minus the cabinet
    # every free cell is enclosed: its 8-neighbours are free or occupied, never outside
    ring = ndimage.binary_dilation(free, structure=np.ones((3, 3))) & ~free
    assert (grid[ring] == 100).all()
    # the rotation was undone
    assert abs(abs(imported.rotation_deg) - 12.0) <= 1.0


def test_boxes_reproduce_ground_truth_walls():
    imported = import_map(_synthetic_slam_map(0.0))
    h, w = imported.grid.shape
    painted = np.zeros((h, w), dtype=bool)
    ox, oy = imported.origin
    for x0, y0, x1, y1 in imported.boxes:
        c0, c1 = round((x0 - ox) / RES), round((x1 - ox) / RES)
        r0, r1 = round((y0 - oy) / RES), round((y1 - oy) / RES)
        painted[r0:r1, c0:c1] = True
    assert (painted == (imported.grid == 100)).all()
    assert not (painted & (imported.grid == 0)).any()


def test_cover_with_boxes_is_exact_and_compact():
    required = np.zeros((20, 30), dtype=bool)
    required[2, 2:28] = required[17, 2:28] = True
    required[2:18, 2] = required[2:18, 27] = True
    allowed = required.copy()
    boxes = cover_with_boxes(required, allowed)
    covered = np.zeros_like(required)
    for r0, c0, r1, c1 in boxes:
        assert allowed[r0:r1, c0:c1].all()
        covered[r0:r1, c0:c1] = True
    assert (covered == required).all()
    assert len(boxes) <= 4


def test_calibrate_odometry_recovers_heading_drift():
    from exploration_sim.realmaps import posegraph as pg

    rng = np.random.default_rng(0)
    n = 400
    # true path: drive 0.1 m per step with gentle random turns
    inc = np.c_[np.full(n - 1, 0.1), np.zeros(n - 1), rng.normal(0, 0.02, n - 1)]
    def chain(inc):
        x = np.zeros((n, 3))
        for k in range(n - 1):
            c, s = math.cos(x[k, 2]), math.sin(x[k, 2])
            x[k + 1] = [x[k, 0] + c * inc[k, 0] - s * inc[k, 1], x[k, 1] + s * inc[k, 0] + c * inc[k, 1],
                        pg._wrap(x[k, 2] + inc[k, 2])]
        return x
    truth = chain(inc)
    k_true = math.radians(2.0)  # odometry misses 2 deg of heading per metre
    bad = inc.copy()
    bad[:, 2] -= k_true * 0.1
    odom = chain(bad)
    i = np.arange(0, n - 5, 3)
    j = i + 5
    rel = pg.Edges(i, j, pg.relative(truth[i], truth[j]), np.ones((len(i), 3)), np.ones(len(i), bool))
    fixed, k = pg.calibrate_odometry(odom, rel, stamps=np.arange(n, dtype=float))
    assert abs(k - k_true) < 1e-6
    assert np.abs(fixed[:, :2] - truth[:, :2]).max() < 1e-6
