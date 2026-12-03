"""Convert a CARMEN laser log into a ROS 2 bag that slam_toolbox can replay.

The bag contains ``/scan`` (frame ``laser``) and, on ``/tf``, the odometry
transform ``odom -> base_link`` plus the fixed ``base_link -> laser`` offset.
(The offset is repeated with every scan rather than put on ``/tf_static``:
a bag replays ``/tf_static`` as volatile, which tf listeners ignore.) Timestamps are shifted so the log starts at t = 1 s.

    ros2 run exploration_sim log_to_bag intel.clf /tmp/intel_bag
"""

from __future__ import annotations

import argparse
import math

import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

from . import carmen


def _stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def _transform(stamp: Time, parent: str, child: str, x: float, y: float, yaw: float) -> TransformStamped:
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x = x
    tf.transform.translation.y = y
    tf.transform.rotation.z = math.sin(yaw / 2)
    tf.transform.rotation.w = math.cos(yaw / 2)
    return tf


def convert(log_path: str, bag_path: str) -> int:
    log = carmen.load(log_path)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for name, type_ in (("/scan", "sensor_msgs/msg/LaserScan"), ("/tf", "tf2_msgs/msg/TFMessage")):
        writer.create_topic(rosbag2_py.TopicMetadata(0, name, type_, "cdr"))

    t0 = log.scans[0].stamp - 1.0

    for scan in log.scans:
        t = scan.stamp - t0
        ns = int(t * 1e9)
        stamp = _stamp(t)
        tf = TFMessage(transforms=[
            _transform(stamp, "odom", "base_link", *scan.odom),
            _transform(stamp, "base_link", "laser", log.laser_offset_x, 0.0, 0.0),
        ])
        writer.write("/tf", serialize_message(tf), ns)
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = "laser"
        msg.angle_min = scan.angle_min
        msg.angle_max = scan.angle_min + scan.angle_increment * (len(scan.ranges) - 1)
        msg.angle_increment = scan.angle_increment
        msg.range_min = 0.05
        msg.range_max = carmen.NO_RETURN_M - 0.1
        msg.ranges = scan.ranges
        writer.write("/scan", serialize_message(msg), ns + 1000)  # tf strictly before its scan
    del writer
    return len(log.scans)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("bag")
    args = parser.parse_args()
    n = convert(args.log, args.bag)
    print(f"wrote {n} scans to {args.bag}")


if __name__ == "__main__":
    main()
