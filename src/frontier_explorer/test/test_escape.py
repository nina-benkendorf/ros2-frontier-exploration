import math

import numpy as np

from frontier_explorer.core import EscapeConfig, EscapePlanner, Motion, WedgeExcuses
from frontier_explorer.core.escape import centre_distance, footprint_clearance, scan_to_points

HL, HW = 0.19, 0.15


def line(x0, y0, x1, y1, step=0.01):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step) + 1)
    return np.column_stack((np.linspace(x0, x1, n), np.linspace(y0, y1, n)))


def test_scan_to_points_applies_laser_offset_and_drops_invalid():
    pts = scan_to_points([1.0, float("inf"), 0.05, 2.0], -math.pi / 2, math.pi / 2, 0.12, 8.0, laser_x_m=0.08)
    assert pts.shape == (2, 2)
    np.testing.assert_allclose(pts[0], [0.08, -1.0], atol=1e-9)   # right
    # Beams at -90, 0, 90, 180 deg; inf and 0.05 m (below range_min) are dropped.
    np.testing.assert_allclose(pts[1], [0.08 - 2.0, 0.0], atol=1e-9)   # behind


def test_footprint_clearance_outside_corner_and_inside():
    assert math.isclose(footprint_clearance(np.array([[0.25, 0.0]]), (0, 0, 0), HL, HW), 0.06)
    assert math.isclose(footprint_clearance(np.array([[0.22, 0.19]]), (0, 0, 0), HL, HW), 0.05)
    assert footprint_clearance(np.array([[0.1, 0.0]]), (0, 0, 0), HL, HW) < 0
    # The same point seen from a pose that moved 0.1 m towards it.
    assert math.isclose(footprint_clearance(np.array([[0.25, 0.0]]), (0.1, 0, 0), HL, HW), -0.04)


def door_frame():
    """Robot in a doorway: the end of a wall sits 1 cm off its front-left corner
    and the wall runs on to the left; open space behind."""
    return line(0.20, 0.16, 0.20, 0.9)


def test_wedged_at_door_frame_backs_away():
    planner = EscapePlanner()
    pts = door_frame()
    assert planner.is_wedged(pts) and not planner.is_free(pts)
    m = planner.best_motion(pts)
    assert m is not None
    floor = min(planner.config.min_clearance_m, planner.clearance(pts))
    assert min(planner.clearance(pts, p) for p in planner.sweep(m)) >= floor - 1e-9
    assert planner.score(pts, planner.sweep(m)[-1]) > planner.score(pts)
    # Forward is blocked by the wall end; the move must not go there.
    assert not (m.kind == "drive" and m.amount > 0)


def test_repeated_steps_free_the_robot():
    planner = EscapePlanner()
    world = door_frame()
    pose = np.zeros(3)
    for _ in range(8):
        # Express the world points in the current robot frame, as a new scan would.
        c, s = math.cos(pose[2]), math.sin(pose[2])
        d = world - pose[:2]
        pts = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
        if planner.is_free(pts):
            break
        m = planner.best_motion(pts)
        assert m is not None
        if m.kind == "drive":
            pose[:2] += m.amount * np.array([c, s])
        else:
            pose[2] += m.amount
    else:
        raise AssertionError("robot not free after 8 steps")


def test_never_moves_closer_when_boxed_in():
    # Walls 1 cm ahead and 1 cm behind, and 1 cm on both sides: every move
    # brings some part of the footprint closer to a wall.
    pts = np.vstack([line(0.20, -0.5, 0.20, 0.5), line(-0.20, -0.5, -0.20, 0.5),
                     line(-0.5, 0.16, 0.5, 0.16), line(-0.5, -0.16, 0.5, -0.16)])
    assert EscapePlanner().best_motion(pts) is None


def test_free_robot_needs_no_escape():
    planner = EscapePlanner()
    pts = line(1.0, -1.0, 1.0, 1.0)   # one wall 1 m ahead
    assert planner.is_free(pts) and not planner.is_wedged(pts)
    assert centre_distance(pts, (0, 0, 0)) > planner.config.target_centre_m


def test_prefers_smallest_freeing_motion():
    planner = EscapePlanner(EscapeConfig())
    # Wall 2 cm ahead, open behind: 0.05 m back is enough to be free?
    # Centre distance needs 0.28 m: 0.21 + 0.05 = 0.26 < 0.28, so 0.10 m is the
    # smallest freeing move.
    pts = line(0.21, -0.5, 0.21, 0.5)
    m = planner.best_motion(pts)
    assert m == Motion("drive", -0.10)


def test_wedge_excuses_limit_per_goal_and_spot():
    ex = WedgeExcuses(per_spot=3, per_goal=2)
    assert ex.allow((0, 0), (5, 5))
    assert ex.allow((0.1, 0), (5.1, 5))
    assert not ex.allow((0, 0.1), (5, 5))       # same goal a third time
    assert ex.allow((0, 0), (9, 9))             # third excuse at this spot
    assert not ex.allow((0, 0), (1, 1))         # spot used up
    assert ex.allow((3, 3), (1, 1))             # somewhere else is fine
    assert ex.used == 4
