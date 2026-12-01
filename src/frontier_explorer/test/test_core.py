import math

import numpy as np
import pytest

from frontier_explorer.core import (
    ExplorationPlanner,
    GoalBlacklist,
    GridMap,
    PlannerConfig,
    RayCaster,
    ReturnBudget,
    compute_reachability,
    find_frontiers,
)

from conftest import make_grid, room


# --------------------------------------------------------------------- grid
def test_world_cell_roundtrip():
    g = GridMap(np.zeros((10, 20), dtype=np.int16), 0.05, -1.0, 2.0)
    r, c = g.world_to_cell(-0.97, 2.12)
    assert (r, c) == (2, 0)
    x, y = g.cell_to_world(r, c)
    assert math.isclose(x, -0.975) and math.isclose(y, 2.125)


def test_classification_treats_uncertain_as_occupied():
    g = GridMap(np.array([[-1, 0, 25, 50, 100]], dtype=np.int16), 0.1, 0, 0)
    assert g.unknown.tolist() == [[True, False, False, False, False]]
    assert g.free.tolist() == [[False, True, True, False, False]]
    assert g.occupied.tolist() == [[False, False, False, True, True]]


# ---------------------------------------------------------------- frontiers
def test_single_straight_frontier_is_one_cluster():
    g = room(unknown_from_col=20)
    fronts = find_frontiers(g, min_length_m=0.3)
    assert len(fronts) == 1
    assert np.all(fronts[0].cells[:, 1] == 19)
    assert fronts[0].size == 28  # interior rows only


def test_l_shaped_frontier_stays_connected():
    g = make_grid([
        "??????",
        "?.....",
        "?.....",
        "?.....",
    ])
    fronts = find_frontiers(g, min_length_m=0.0)
    assert len(fronts) == 1


def test_speckle_is_filtered():
    data = np.zeros((20, 20), dtype=np.int16)
    data[10, 10] = -1  # a single unobserved cell inside known free space
    g = GridMap(data, 0.05, 0, 0)
    assert find_frontiers(g, min_length_m=0.3) == []


def test_no_frontiers_in_closed_room():
    assert find_frontiers(room()) == []


# ------------------------------------------------------------- reachability
def test_reachability_respects_walls_and_footprint():
    data = np.zeros((40, 60), dtype=np.int16)
    data[:, 30] = 100            # dividing wall
    data[30:34, 30] = 0          # 0.4 m door, off the straight line
    g = GridMap(data, 0.1, 0, 0)
    wide = compute_reachability(g, (1.0, 2.0), robot_radius_m=0.12, comfort_clearance_m=0.12)
    assert np.isfinite(wide.cost_to_world(5.0, 2.0))
    # Path must go through the door, so it is longer than the straight line.
    assert wide.cost_to_world(5.0, 2.0) > 4.0
    narrow = compute_reachability(g, (1.0, 2.0), robot_radius_m=0.3)
    assert not np.isfinite(narrow.cost_to_world(5.0, 2.0, snap_radius_m=0.1))


def test_reachability_snaps_source_out_of_wall_clearance():
    g = room()
    field = compute_reachability(g, (0.15, 1.5), robot_radius_m=0.2)
    assert field.source_cell is not None
    assert np.isfinite(field.cost_to_world(2.0, 1.5))


def test_straight_path_cost_close_to_euclidean_in_open_space():
    g = GridMap(np.zeros((50, 50), dtype=np.int16), 0.1, 0, 0)
    field = compute_reachability(g, (2.5, 2.5), robot_radius_m=0.1, comfort_clearance_m=0.1)
    assert field.cost_to_world(4.5, 2.5) == pytest.approx(2.0, abs=0.15)


# ----------------------------------------------------------- information gain
def test_raycaster_stops_at_walls():
    g = room(unknown_from_col=20)
    caster = RayCaster(max_range_m=2.0, resolution=0.1, num_rays=90)
    open_view = caster.visible_unknown(g, 15, 18)
    walled = g.data.copy()
    walled[:, 19] = 100
    blocked = GridMap(walled, 0.1, 0, 0)
    assert open_view > 50
    assert caster.visible_unknown(blocked, 15, 18) == 0


# ---------------------------------------------------------------- blacklist
def test_blacklist_escalates_and_expires():
    bl = GoalBlacklist(base_radius_m=0.5, base_ttl_s=10.0, max_ttl_s=100.0)
    bl.add_failure(1.0, 1.0, now=0.0)
    assert bl.is_blocked(1.3, 1.0, now=5.0)
    assert not bl.is_blocked(1.3, 1.0, now=11.0)
    e = bl.add_failure(1.1, 1.0, now=12.0)  # same place again
    assert e.strikes == 2 and e.radius_m > 0.5
    assert bl.is_blocked(1.0, 1.0, now=12.0 + 19.0)


def test_blacklist_locations_are_independent():
    bl = GoalBlacklist(base_ttl_s=10.0)
    bl.add_failure(0.0, 0.0, now=0.0)
    bl.add_failure(5.0, 5.0, now=0.0)
    bl.add_failure(5.0, 5.0, now=1.0)
    entries = {(round(e.x), round(e.y)): e.strikes for e in bl.active(1.0)}
    assert entries == {(0, 0): 1, (5, 5): 2}


# ------------------------------------------------------------------ planner
def two_frontier_world():
    # Left half explored; one opening far east and one close north.
    data = np.full((60, 80), -1, dtype=np.int16)
    data[5:35, 5:40] = 0
    data[5:35, 4] = data[5:35, 40] = 100
    data[4, 4:41] = data[35, 4:41] = 100
    data[15:25, 40] = 0     # east opening (1 m)
    data[35, 20:30] = 0     # north opening (1 m)
    return GridMap(data, 0.1, 0, 0)


def test_planner_prefers_nearer_of_equal_frontiers():
    g = two_frontier_world()
    planner = ExplorationPlanner(PlannerConfig(robot_radius_m=0.15, comfort_clearance_m=0.3))
    near_north = planner.plan(g, (2.5, 3.0), robot_yaw=math.pi / 2)
    assert near_north.best is not None
    assert near_north.best.y > 3.0  # north opening
    near_east = planner.plan(g, (3.6, 2.0), robot_yaw=0.0)
    assert near_east.best.x > 3.6  # east opening


def test_planner_skips_blacklisted_and_unreachable():
    g = two_frontier_world()
    planner = ExplorationPlanner(PlannerConfig(robot_radius_m=0.15, comfort_clearance_m=0.3))
    first = planner.plan(g, (2.5, 3.0), robot_yaw=math.pi / 2).best
    bl = GoalBlacklist(base_radius_m=1.0)
    bl.add_failure(first.x, first.y, now=0.0)
    second = planner.plan(g, (2.5, 3.0), robot_yaw=math.pi / 2, blacklist=bl, now=1.0).best
    assert second is not None and math.hypot(second.x - first.x, second.y - first.y) > 1.0


def test_hysteresis_keeps_current_goal():
    g = two_frontier_world()
    planner = ExplorationPlanner(PlannerConfig(robot_radius_m=0.15, comfort_clearance_m=0.3))
    res = planner.plan(g, (3.0, 2.5), robot_yaw=0.0)
    assert len(res.candidates) == 2
    runner_up = res.candidates[1]
    if res.candidates[0].utility < planner.config.switch_margin * runner_up.utility:
        assert planner.choose(res, (runner_up.x, runner_up.y)) is runner_up


def test_goal_becomes_stale_once_explored():
    g = two_frontier_world()
    planner = ExplorationPlanner(PlannerConfig(robot_radius_m=0.15, comfort_clearance_m=0.3))
    res = planner.plan(g, (2.5, 3.0), robot_yaw=0.0)
    goal = (res.best.x, res.best.y)
    assert not planner.goal_is_stale(res, goal)
    explored = g.data.copy()
    explored[explored < 0] = 0
    res2 = planner.plan(GridMap(explored, 0.1, 0, 0), (2.5, 3.0), 0.0)
    assert planner.goal_is_stale(res2, goal)
    assert res2.best is None


# ------------------------------------------------------------------- budget
def test_return_budget():
    b = ReturnBudget(time_limit_s=600, nominal_speed_mps=0.2, safety_factor=1.5, reserve_s=30)
    assert not b.must_return(elapsed_s=100, home_path_m=10.0)   # needs 105 s
    assert b.must_return(elapsed_s=500, home_path_m=10.0)
    assert b.must_return(elapsed_s=430, home_path_m=float("inf"))
