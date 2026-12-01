"""Mission evaluator: referee for an explore-and-return run.

Holds information the robot never sees (the ground-truth floor plan and
ground-truth pose) and turns a run into a report:

* ``coverage``          fraction of reachable floor area present in the SLAM map
* ``distance_to_home``  ground-truth distance between final and spawn pose
* ``path_length_m``     ground-truth distance driven
* ``collisions``        bumper contact events (debounced)
* ``elapsed_s``         simulated time from start to completion

The run ends when the robot calls ``/mission/complete`` or the time limit
expires. Outputs go to ``results_dir``: ``report.yaml``, ``coverage.png``
(ground truth, covered/missed area, trajectory) and the final SLAM map.
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from ros_gz_interfaces.msg import Contacts
from std_srvs.srv import Trigger

from .animation import Frame, render_gif
from .scoring import GroundTruth, SlamSnapshot, coverage


class MissionEvaluator(Node):
    def __init__(self) -> None:
        super().__init__("mission_evaluator")
        p = self.declare_parameter
        self.gt = GroundTruth.load(p("ground_truth_map", "").value)
        self.world = p("world", "unknown").value
        self.seed = int(p("seed", 0).value)
        self.spawn = (float(p("spawn_x", 0.0).value), float(p("spawn_y", 0.0).value), float(p("spawn_yaw", 0.0).value))
        self.time_limit_s = float(p("time_limit_s", 900.0).value)
        self.home_tolerance_m = float(p("home_tolerance_m", 0.3).value)
        self.coverage_goal = float(p("coverage_goal", 0.85).value)
        results_dir = p("results_dir", "").value or f"results/{datetime.now():%Y%m%d_%H%M%S}"
        self.results_dir = Path(results_dir)
        self.shutdown_on_finish = bool(p("shutdown_on_finish", True).value)
        self.frame_period_s = float(p("animation_frame_period_s", 5.0).value)

        self.region = self.gt.reachable_free(self.spawn[:2])
        self.slam: Optional[SlamSnapshot] = None
        self.trajectory: list[tuple[float, float]] = []
        self.path_length = 0.0
        self.collisions = 0
        self._last_contact_t = -1e9
        self._start_t: Optional[float] = None
        self._wall_start = time.monotonic()
        self.finished = False
        self.frames: list[Frame] = []
        self._last_frame_t = -1e9

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", self._on_map, qos)
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_gt, 10)
        self.create_subscription(Contacts, "/bumper/contacts", self._on_contacts, 10)
        self.create_service(Trigger, "/mission/complete", self._on_complete)
        self.create_timer(1.0, self._check_timeout)
        self.get_logger().info(
            f"evaluating '{self.world}' seed {self.seed}: spawn {self.spawn}, "
            f"{self.region.sum() * self.gt.resolution ** 2:.1f} m2 reachable, limit {self.time_limit_s:.0f}s"
        )

    # ----------------------------------------------------------------- inputs
    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_map(self, msg: OccupancyGrid) -> None:
        data = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        self.slam = SlamSnapshot(data, msg.info.resolution, (msg.info.origin.position.x, msg.info.origin.position.y))

    def _on_gt(self, msg: Odometry) -> None:
        if self._start_t is None:
            self._start_t = self._sim_now()
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if self.trajectory:
            px, py = self.trajectory[-1]
            step = math.hypot(x - px, y - py)
            if step < 0.01:
                return
            self.path_length += step
        self.trajectory.append((x, y))

    def _on_contacts(self, msg: Contacts) -> None:
        if not msg.contacts:
            return
        now = self._sim_now()
        if now - self._last_contact_t > 1.0:
            self.collisions += 1
            self.get_logger().warn(f"collision #{self.collisions}")
        self._last_contact_t = now

    # -------------------------------------------------------------- finishing
    def _elapsed(self) -> float:
        return 0.0 if self._start_t is None else self._sim_now() - self._start_t

    def _check_timeout(self) -> None:
        self._record_frame()
        if not self.finished and self._start_t is not None and self._elapsed() >= self.time_limit_s:
            self.get_logger().warn("time limit reached")
            self._finalize(timed_out=True)

    def _record_frame(self) -> None:
        if self.finished or self._start_t is None or self.slam is None or self.frame_period_s <= 0:
            return
        elapsed = self._elapsed()
        if elapsed - self._last_frame_t < self.frame_period_s:
            return
        self._last_frame_t = elapsed
        cov, seen = coverage(self.gt, self.region, self.slam, self.spawn)
        self.frames.append(Frame(elapsed, seen, len(self.trajectory), cov))

    def _on_complete(self, _req, resp):
        if self.finished:
            resp.success, resp.message = False, "mission already finished"
            return resp
        report = self._finalize(timed_out=False)
        resp.success = True
        resp.message = f"coverage {report['coverage']:.1%}, {report['distance_to_home_m']:.2f} m from home"
        return resp

    def _finalize(self, timed_out: bool, interrupted: bool = False) -> dict:
        self.finished = True
        cov, seen = (0.0, np.zeros_like(self.region))
        if self.slam is not None:
            cov, seen = coverage(self.gt, self.region, self.slam, self.spawn)
        end = self.trajectory[-1] if self.trajectory else self.spawn[:2]
        dist_home = math.hypot(end[0] - self.spawn[0], end[1] - self.spawn[1])
        report = {
            "world": self.world,
            "seed": self.seed,
            "spawn": [round(v, 3) for v in self.spawn],
            "coverage": round(cov, 4),
            "reachable_area_m2": round(float(self.region.sum()) * self.gt.resolution**2, 2),
            "distance_to_home_m": round(dist_home, 3),
            "elapsed_s": round(self._elapsed(), 1),
            "wall_time_s": round(time.monotonic() - self._wall_start, 1),
            "path_length_m": round(self.path_length, 2),
            "collisions": self.collisions,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "success": bool(
                not timed_out and cov >= self.coverage_goal and dist_home <= self.home_tolerance_m
            ),
            "criteria": {
                "coverage_goal": self.coverage_goal,
                "home_tolerance_m": self.home_tolerance_m,
                "time_limit_s": self.time_limit_s,
            },
        }
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
        try:
            self._save_figure(seen, report)
            self._save_slam_map()
            if self.frames:
                self.frames.append(Frame(report["elapsed_s"], seen, len(self.trajectory), cov))
                render_gif(self.gt, self.region, self.frames, self.trajectory, self.spawn[:2],
                           self.results_dir / "exploration.gif", f"{self.world} (seed {self.seed})")
        except Exception as exc:  # plotting must never lose the report
            self.get_logger().error(f"could not render figures: {exc}")
        self.get_logger().info(f"report written to {self.results_dir}: {report}")
        if self.shutdown_on_finish and not interrupted:
            self.create_timer(2.0, lambda: rclpy.try_shutdown())
        return report

    def _save_figure(self, seen: np.ndarray, report: dict) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        gt = self.gt
        img = np.ones(gt.grid.shape + (3,))
        img[gt.grid == 100] = (0.15, 0.15, 0.18)
        img[gt.grid < 0] = (0.85, 0.85, 0.85)
        img[self.region & ~seen] = (0.93, 0.45, 0.40)
        img[seen] = (0.62, 0.85, 0.62)
        h, w = gt.grid.shape
        extent = [gt.origin[0], gt.origin[0] + w * gt.resolution, gt.origin[1], gt.origin[1] + h * gt.resolution]
        fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.8))
        ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
        if self.trajectory:
            t = np.asarray(self.trajectory)
            ax.plot(t[:, 0], t[:, 1], color="#1f4e9c", lw=1.2, label="trajectory")
            ax.plot(*t[-1], "o", color="#1f4e9c", ms=7, label="final pose")
        ax.plot(self.spawn[0], self.spawn[1], "*", color="#d4a017", ms=16, mec="k", label="home (spawn)")
        handles, _ = ax.get_legend_handles_labels()
        handles += [Patch(color=(0.62, 0.85, 0.62), label="observed"), Patch(color=(0.93, 0.45, 0.40), label="missed")]
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_title(
            f"{report['world']} (seed {report['seed']}): coverage {report['coverage']:.1%}, "
            f"{report['elapsed_s']:.0f} s, home error {report['distance_to_home_m']:.2f} m"
        )
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.tight_layout()
        fig.savefig(self.results_dir / "coverage.png", dpi=110)
        plt.close(fig)

    def _save_slam_map(self) -> None:
        if self.slam is None:
            return
        d = self.slam.data
        img = np.where(d < 0, 205, np.where(d > 50, 0, 254)).astype(np.uint8)[::-1]
        with open(self.results_dir / "slam_map.pgm", "wb") as f:
            f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
            f.write(img.tobytes())
        (self.results_dir / "slam_map.yaml").write_text(
            f"image: slam_map.pgm\nmode: trinary\nresolution: {self.slam.resolution}\n"
            f"origin: [{self.slam.origin[0]}, {self.slam.origin[1]}, 0.0]\nnegate: 0\n"
            "occupied_thresh: 0.65\nfree_thresh: 0.25\n"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionEvaluator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if not node.finished:
            node._finalize(timed_out=False, interrupted=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
