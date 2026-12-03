"""ROS 2 node: autonomous frontier exploration followed by return to home.

Contract with the rest of the system:

* subscribes ``/map`` (``nav_msgs/OccupancyGrid``, e.g. from slam_toolbox)
* drives via the Nav2 ``navigate_to_pose``, ``backup`` and
  ``drive_on_heading`` actions
* calls a ``std_srvs/Trigger`` service (default ``/mission/complete``) once
  it is back home, so an external evaluator or a fleet manager knows the
  survey is finished

Home is where the robot was started, stored as a pose in the SLAM ``map``
frame. The map frame is anchored to the first scan and loop closures correct
the robot's pose *relative to it*, so this anchor stays valid over a long
mission. The odometry origin does not: wheel slip makes it drift away from
the true start (0.3-0.4 m over a 90 m run in testing), so "back at the odom
origin" is not the same as "back home".
"""

from __future__ import annotations

import json
import math
import time
from enum import Enum
from typing import Optional

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Point, PoseStamped, Quaternion
from nav2_msgs.action import BackUp, DriveOnHeading, NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .core import ExplorationPlanner, GoalBlacklist, GridMap, PlannerConfig, ReturnBudget


class State(Enum):
    WAITING = "waiting_for_map"
    EXPLORING = "exploring"
    RETURNING = "returning_home"
    DONE = "done"


def yaw_to_quaternion(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def quaternion_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ExplorerNode(Node):
    def __init__(self) -> None:
        super().__init__("frontier_explorer")

        p = self.declare_parameter
        self.map_frame = p("map_frame", "map").value
        self.odom_frame = p("odom_frame", "odom").value
        self.base_frame = p("base_frame", "base_link").value
        self.period_s = float(p("planning_period_s", 1.0).value)
        self.time_limit_s = float(p("time_limit_s", 900.0).value)
        self.home_tolerance_m = float(p("home_tolerance_m", 0.2).value)
        self.max_home_attempts = int(p("max_home_attempts", 6).value)
        self.stuck_timeout_s = float(p("stuck_timeout_s", 20.0).value)
        self.stuck_distance_m = float(p("stuck_distance_m", 0.2).value)
        self.min_goal_hold_s = float(p("min_goal_hold_s", 4.0).value)
        self.empty_plans_to_finish = int(p("empty_plans_to_finish", 3).value)
        self.revisit_limit = int(p("revisit_limit", 2).value)
        self.explore_bt = p("explore_behavior_tree", "").value
        self.home_bt = p("home_behavior_tree", "").value
        self.complete_service = p("complete_service", "/mission/complete").value

        cfg = PlannerConfig(
            robot_radius_m=float(p("robot_radius_m", 0.22).value),
            comfort_clearance_m=float(p("comfort_clearance_m", 0.5).value),
            wall_penalty=float(p("wall_penalty", 2.0).value),
            min_frontier_length_m=float(p("min_frontier_length_m", 0.3).value),
            gain_range_m=float(p("gain_range_m", 4.0).value),
            min_gain_m2=float(p("min_gain_m2", 0.4).value),
            distance_decay=float(p("distance_decay", 0.15).value),
            heading_weight=float(p("heading_weight", 0.35).value),
            min_goal_distance_m=float(p("min_goal_distance_m", 0.5).value),
            switch_margin=float(p("switch_margin", 1.4).value),
        )
        self.planner = ExplorationPlanner(cfg)
        self.blacklist = GoalBlacklist(
            base_radius_m=float(p("blacklist_radius_m", 0.5).value),
            base_ttl_s=float(p("blacklist_ttl_s", 60.0).value),
        )
        self.budget = ReturnBudget(
            time_limit_s=self.time_limit_s,
            nominal_speed_mps=float(p("nominal_speed_mps", 0.2).value),
            safety_factor=float(p("return_safety_factor", 1.5).value),
            reserve_s=float(p("return_reserve_s", 45.0).value),
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.backup_client = ActionClient(self, BackUp, "backup")
        self.forward_client = ActionClient(self, DriveOnHeading, "drive_on_heading")
        self.complete_client = self.create_client(Trigger, self.complete_service)
        self.marker_pub = self.create_publisher(MarkerArray, "~/markers", 1)
        self.status_pub = self.create_publisher(String, "~/status", 1)

        self.state = State.WAITING
        self.grid: Optional[GridMap] = None
        self._home: Optional[tuple[float, float, float]] = None
        self.start_time: Optional[Time] = None

        self._goal_handle = None
        self._goal_seq = 0
        self._goal_kind: Optional[str] = None
        self._goal_xy: Optional[tuple[float, float]] = None
        self._goal_sent_at: Optional[Time] = None
        self._goal_pending = False
        self._recovering = False
        self._consecutive_failures = 0
        self._home_attempts = 0
        self._empty_plans = 0
        self._visits: dict[tuple[int, int], int] = {}
        self._progress_anchor: Optional[tuple[float, float, Time]] = None
        self._stats = {"goals_sent": 0, "goals_succeeded": 0, "goals_failed": 0, "preemptions": 0,
                       "backups": 0, "forward_escapes": 0, "plan_ms": 0.0}

        self.create_timer(self.period_s, self._tick)
        self.get_logger().info("frontier_explorer ready, waiting for /map")

    # ================================================================ inputs
    def _on_map(self, msg: OccupancyGrid) -> None:
        self.grid = GridMap.from_flat(
            msg.data,
            msg.info.width,
            msg.info.height,
            msg.info.resolution,
            msg.info.origin.position.x,
            msg.info.origin.position.y,
        )

    def _lookup(self, target: str, source: str):
        try:
            return self.tf_buffer.lookup_transform(target, source, Time())
        except TransformException:
            return None

    def _robot_pose(self) -> Optional[tuple[float, float, float]]:
        tf = self._lookup(self.map_frame, self.base_frame)
        if tf is None:
            return None
        t = tf.transform
        return t.translation.x, t.translation.y, quaternion_to_yaw(t.rotation)

    def _home_pose(self) -> Optional[tuple[float, float, float]]:
        """Start pose in the SLAM map frame (captured when exploration begins)."""
        return self._home

    def _distance_from_home(self) -> Optional[float]:
        pose = self._robot_pose()
        if pose is None or self._home is None:
            return None
        return math.hypot(pose[0] - self._home[0], pose[1] - self._home[1])

    def _elapsed_s(self) -> float:
        if self.start_time is None:
            return 0.0
        return (self.get_clock().now() - self.start_time).nanoseconds * 1e-9

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ================================================================== tick
    def _tick(self) -> None:
        if self.state == State.DONE:
            return
        if self.state == State.WAITING:
            start = self._robot_pose()
            if self.grid is not None and start is not None and self.nav_client.server_is_ready():
                self._home = start
                self.get_logger().info(f"home anchored in map frame at ({start[0]:.2f}, {start[1]:.2f})")
                self.start_time = self.get_clock().now()
                self.state = State.EXPLORING
                self.get_logger().info("map, TF and Nav2 available: exploring")
            return
        pose = self._robot_pose()
        if pose is None or self.grid is None:
            return
        if self.state == State.EXPLORING:
            self._explore_step(pose)
        elif self.state == State.RETURNING:
            self._return_step(pose)
        self._publish_status(pose)

    # ------------------------------------------------------------- exploring
    def _explore_step(self, pose) -> None:
        x, y, yaw = pose
        t0 = time.perf_counter()
        result = self.planner.plan(self.grid, (x, y), yaw, self.blacklist, self._now_s())
        self._stats["plan_ms"] = (time.perf_counter() - t0) * 1e3
        self._publish_markers(result)

        home = self._home_pose()
        home_cost = result.reachability.cost_to_world(home[0], home[1], 0.6) if home else float("inf")
        if self.budget.must_return(self._elapsed_s(), home_cost):
            self.get_logger().info(
                f"time budget: {self._elapsed_s():.0f}s elapsed, home path {home_cost:.1f} m -> returning"
            )
            self._start_return()
            return

        if self._recovering or self._goal_pending:
            return

        if self._goal_kind == "explore":
            if self._check_stuck(x, y):
                return
            held = (self.get_clock().now() - self._goal_sent_at).nanoseconds * 1e-9
            if self.planner.goal_is_stale(result, self._goal_xy):
                self.get_logger().info("current frontier already observed, re-planning")
                choice = self.planner.choose(result, None)
                if choice is not None:
                    # Replace the goal by preemption rather than cancel + send:
                    # a cancel that reaches bt_navigator after the new goal
                    # would abort the new goal instead.
                    self._stats["preemptions"] += 1
                    self._send_explore_goal(choice, pose)
                    return
                self._cancel_goal()
            elif held < self.min_goal_hold_s:
                return
            else:
                choice = self.planner.choose(result, self._goal_xy)
                if choice is not None and math.hypot(choice.x - self._goal_xy[0], choice.y - self._goal_xy[1]) > 0.5:
                    self._stats["preemptions"] += 1
                    self._send_explore_goal(choice, pose)
                return

        if self._goal_kind is not None:
            return

        choice = self.planner.choose(result, None)
        if choice is None:
            self._empty_plans += 1
            if self._empty_plans >= self.empty_plans_to_finish:
                self.get_logger().info(
                    f"no worthwhile reachable frontiers ({len(result.frontiers)} total, "
                    f"{result.unreachable_frontiers} unreachable): exploration complete"
                )
                self._start_return()
            return
        self._empty_plans = 0
        self._send_explore_goal(choice, pose)

    def _send_explore_goal(self, cand, pose) -> None:
        yaw = math.atan2(cand.y - pose[1], cand.x - pose[0])
        self.get_logger().info(
            f"goal ({cand.x:.2f}, {cand.y:.2f}) gain {cand.gain_m2:.1f} m2 path {cand.path_cost_m:.1f} m"
        )
        self._send_nav_goal("explore", cand.x, cand.y, yaw, self.explore_bt)

    def _check_stuck(self, x: float, y: float) -> bool:
        now = self.get_clock().now()
        if self._progress_anchor is None:
            self._progress_anchor = (x, y, now)
            return False
        ax, ay, at = self._progress_anchor
        if math.hypot(x - ax, y - ay) > self.stuck_distance_m:
            self._progress_anchor = (x, y, now)
            return False
        if (now - at).nanoseconds * 1e-9 < self.stuck_timeout_s:
            return False
        self.get_logger().warn("no progress towards goal, abandoning it")
        gx, gy = self._goal_xy
        self.blacklist.add_failure(gx, gy, self._now_s())
        self._cancel_goal()
        self._backup()
        return True

    # ------------------------------------------------------------- returning
    def _start_return(self) -> None:
        self.state = State.RETURNING
        self._cancel_goal()
        self._home_attempts = 0

    def _return_step(self, pose) -> None:
        if self._recovering or self._goal_pending:
            return
        home = self._home_pose()
        if home is None:
            return
        if self._goal_kind is not None:
            return
        dist = self._distance_from_home()
        if dist is not None and dist <= self.home_tolerance_m:
            self._finish(f"home reached ({dist:.2f} m)")
            return
        if self._home_attempts >= self.max_home_attempts:
            self._finish(f"giving up after {self._home_attempts} attempts ({dist:.2f} m from home)")
            return
        self._home_attempts += 1
        self.get_logger().info(f"returning home, attempt {self._home_attempts}")
        self._send_nav_goal("home", home[0], home[1], home[2], self.home_bt)

    def _finish(self, reason: str) -> None:
        self.get_logger().info(f"mission finished: {reason}")
        self.state = State.DONE
        self._publish_status(self._robot_pose() or (0.0, 0.0, 0.0), reason)
        if not self.complete_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(f"{self.complete_service} not available; nothing to notify")
            return
        future = self.complete_client.call_async(Trigger.Request())
        future.add_done_callback(
            lambda f: self.get_logger().info(f"completion acknowledged: {f.result().message if f.result() else 'no reply'}")
        )

    # ------------------------------------------------------------ navigation
    def _send_nav_goal(self, kind: str, x: float, y: float, yaw: float, bt: str) -> None:
        if self.grid is not None and not self.grid.contains_world(x, y):
            self.get_logger().warn(f"goal ({x:.2f}, {y:.2f}) outside the map, skipped")
            if kind == "explore":
                self.blacklist.add_failure(x, y, self._now_s())
            return
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position = Point(x=float(x), y=float(y), z=0.0)
        goal.pose.pose.orientation = yaw_to_quaternion(yaw)
        goal.behavior_tree = bt or ""

        self._goal_seq += 1
        seq = self._goal_seq
        self._goal_kind = kind
        self._goal_xy = (x, y)
        self._goal_sent_at = self.get_clock().now()
        self._goal_pending = True
        self._progress_anchor = None
        self._stats["goals_sent"] += 1
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(lambda f: self._on_goal_accepted(f, seq))

    def _on_goal_accepted(self, future, seq: int) -> None:
        if seq != self._goal_seq:
            return
        self._goal_pending = False
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().warn("goal rejected by Nav2")
            self._on_goal_done(GoalStatus.STATUS_ABORTED, seq)
            return
        self._goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._on_goal_done(f.result().status, seq))

    def _on_goal_done(self, status: int, seq: int) -> None:
        if seq != self._goal_seq:
            return  # result of a goal we already replaced or cancelled
        kind, (gx, gy) = self._goal_kind, self._goal_xy
        self._goal_kind = None
        self._goal_handle = None
        now = self._now_s()

        if status == GoalStatus.STATUS_SUCCEEDED:
            self._stats["goals_succeeded"] += 1
            self._consecutive_failures = 0
            if kind == "explore":
                key = (round(gx / 0.5), round(gy / 0.5))
                self._visits[key] = self._visits.get(key, 0) + 1
                if self._visits[key] > self.revisit_limit:
                    # Reached repeatedly but the frontier never clears: a spot
                    # the laser cannot observe (glass, range edge, clutter).
                    self.get_logger().info(f"({gx:.2f}, {gy:.2f}) reached repeatedly without new information")
                    self.blacklist.add_failure(gx, gy, now)
            return
        if status == GoalStatus.STATUS_CANCELED:
            return

        self._stats["goals_failed"] += 1
        self._consecutive_failures += 1
        self.get_logger().warn(f"{kind} goal ({gx:.2f}, {gy:.2f}) failed (status {status})")
        if kind == "explore":
            self.blacklist.add_failure(gx, gy, now)
        if self._consecutive_failures >= 2 or kind == "home":
            # Repeated failures are usually the robot wedged against something
            # rather than every goal being unreachable: free it first.
            self._backup()

    def _cancel_goal(self) -> None:
        self._goal_seq += 1  # invalidate callbacks of the outstanding goal
        if self._goal_handle is not None:
            self._goal_handle.cancel_goal_async()
        self._goal_handle = None
        self._goal_kind = None
        self._goal_pending = False

    def _backup(self, distance_m: float = 0.35) -> None:
        if not self.backup_client.server_is_ready():
            return
        self._recovering = True
        self._stats["backups"] += 1
        goal = BackUp.Goal()
        goal.target = Point(x=float(distance_m), y=0.0, z=0.0)
        goal.speed = 0.1
        goal.time_allowance = DurationMsg(sec=6)
        future = self.backup_client.send_goal_async(goal)

        def accepted(f):
            handle = f.result()
            if handle is None or not handle.accepted:
                self._recovering = False
                return
            handle.get_result_async().add_done_callback(backed_up)

        def backed_up(f):
            if f.result().status == GoalStatus.STATUS_ABORTED:
                # Wall behind: wedged nose-out is common in narrow pockets,
                # where driving forward is the only free move.
                self._drive_forward()
            else:
                self._recovering = False

        future.add_done_callback(accepted)

    def _drive_forward(self, distance_m: float = 0.3) -> None:
        """Escape forward (collision-checked by Nav2) after a failed backup."""
        if not self.forward_client.server_is_ready():
            self._recovering = False
            return
        self._stats["forward_escapes"] += 1
        self.get_logger().info("backup blocked, trying to drive forward")
        goal = DriveOnHeading.Goal()
        goal.target = Point(x=float(distance_m), y=0.0, z=0.0)
        goal.speed = 0.1
        goal.time_allowance = DurationMsg(sec=6)

        def accepted(f):
            handle = f.result()
            if handle is None or not handle.accepted:
                self._recovering = False
                return
            handle.get_result_async().add_done_callback(done)

        def done(f):
            self.get_logger().info(f"forward escape finished (status {f.result().status})")
            self._recovering = False

        self.forward_client.send_goal_async(goal).add_done_callback(accepted)

    # ======================================================== introspection
    def _publish_status(self, pose, note: str = "") -> None:
        status = {
            "state": self.state.value,
            "elapsed_s": round(self._elapsed_s(), 1),
            "pose": [round(v, 3) for v in pose],
            "goal": self._goal_xy if self._goal_kind else None,
            "goal_kind": self._goal_kind,
            "blacklisted": len(self.blacklist.active(self._now_s())),
            **self._stats,
        }
        if note:
            status["note"] = note
        self.status_pub.publish(String(data=json.dumps(status)))

    def _publish_markers(self, result) -> None:
        if self.marker_pub.get_subscription_count() == 0:
            return
        stamp = self.get_clock().now().to_msg()
        grid = result.reachability.grid
        arr = MarkerArray()

        frontier = Marker()
        frontier.header.frame_id = self.map_frame
        frontier.header.stamp = stamp
        frontier.ns, frontier.id, frontier.type = "frontiers", 0, Marker.POINTS
        frontier.scale.x = frontier.scale.y = grid.resolution
        frontier.color = ColorRGBA(r=1.0, g=0.55, b=0.0, a=0.9)
        rows, cols = np.nonzero(result.frontier_cells)
        if rows.size:
            xs, ys = grid.cell_to_world(rows, cols)
            frontier.points = [Point(x=float(a), y=float(b), z=0.02) for a, b in zip(np.atleast_1d(xs), np.atleast_1d(ys))]
        arr.markers.append(frontier)

        clear = Marker()
        clear.header.frame_id = self.map_frame
        clear.ns, clear.action = "candidates", Marker.DELETEALL
        arr.markers.append(clear)
        top = result.candidates[0].utility if result.candidates else 1.0
        for i, c in enumerate(result.candidates[:20]):
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = stamp
            m.ns, m.id, m.type = "candidates", i + 1, Marker.SPHERE
            m.pose.position = Point(x=c.x, y=c.y, z=0.1)
            m.pose.orientation.w = 1.0
            s = 0.12 + 0.25 * (c.utility / top if top > 0 else 0)
            m.scale.x = m.scale.y = m.scale.z = s
            m.color = ColorRGBA(r=0.1, g=0.8, b=0.3, a=0.9) if i == 0 else ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.6)
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExplorerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
