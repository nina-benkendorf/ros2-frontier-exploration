"""Gazebo Harmonic world + scout robot + ROS bridge.

The spawn pose is sampled deterministically from the ground-truth map for a
given ``seed`` (a pose with free space around it), so runs are reproducible.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from exploration_sim.launch_utils import spawn_pose


def _setup(context):
    share = get_package_share_directory("exploration_sim")
    world = LaunchConfiguration("world").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    rate = LaunchConfiguration("sim_rate").perform(context)
    x, y, yaw = spawn_pose(world, seed)

    world_file = os.path.join(share, "worlds", f"{world}.sdf")
    gz_server = ExecuteProcess(
        cmd=["gz", "sim", "-s", "-r", "--headless-rendering", "-z", rate, "-v", "2", world_file],
        output="screen",
        name="gz_server",
    )
    gz_gui = ExecuteProcess(
        cmd=["gz", "sim", "-g", "-v", "2"],
        output="screen",
        condition=IfCondition(LaunchConfiguration("gui")),
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", world,
            "-file", os.path.join(share, "models", "scout", "model.sdf"),
            "-name", "scout",
            "-x", str(x), "-y", str(y), "-z", "0.02", "-Y", str(yaw),
        ],
        output="screen",
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml"), "use_sim_time": True}],
        output="screen",
    )
    lidar_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["--x", "0.08", "--z", "0.20", "--frame-id", "base_link", "--child-frame-id", "lidar_link"],
        parameters=[{"use_sim_time": True}],
    )
    return [gz_server, gz_gui, spawn, bridge, lidar_tf]


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(get_package_share_directory("exploration_sim"), "models")),
        DeclareLaunchArgument("world", default_value="apartment", description="apartment | office | warehouse | rooms"),
        DeclareLaunchArgument("seed", default_value="1", description="spawn pose seed"),
        DeclareLaunchArgument("gui", default_value="false", description="open the Gazebo client"),
        DeclareLaunchArgument("sim_rate", default_value="250",
                              description="physics updates per second (250 = real time at 4 ms steps)"),
        OpaqueFunction(function=_setup),
    ])
