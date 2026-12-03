"""One-shot explore-and-return mission.

Starts the Gazebo world, slam_toolbox, a minimal Nav2 stack, the frontier
explorer and the evaluator. The whole launch shuts down once the evaluator
has written its report, which makes it suitable for batch benchmarking.

    ros2 launch exploration_bringup explore.launch.py world:=office seed:=3
"""

import os
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    bringup = get_package_share_directory("exploration_bringup")
    sim = get_package_share_directory("exploration_sim")
    from exploration_sim.launch_utils import spawn_pose  # noqa: E402 (installed with the package)

    world = LaunchConfiguration("world").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    time_limit = float(LaunchConfiguration("time_limit_s").perform(context))
    results_dir = LaunchConfiguration("results_dir").perform(context) or os.path.join(
        "/ws/results", f"{world}_seed{seed}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    x, y, yaw = spawn_pose(world, seed)
    sim_time = {"use_sim_time": True}

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(sim, "launch", "sim.launch.py")),
        launch_arguments={
            "world": world,
            "seed": str(seed),
            "gui": LaunchConfiguration("gui"),
            "sim_rate": LaunchConfiguration("sim_rate"),
        }.items(),
    )

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")
        ),
        launch_arguments={
            "use_sim_time": "true",
            "slam_params_file": os.path.join(bringup, "config", "slam_toolbox.yaml"),
        }.items(),
    )

    nav2_params = os.path.join(bringup, "config", "nav2.yaml")
    explore_bt = os.path.join(bringup, "behavior_trees", "explore.xml")
    home_bt = os.path.join(bringup, "behavior_trees", "return_home.xml")
    nav2 = [
        Node(package="nav2_controller", executable="controller_server", output="screen",
             parameters=[nav2_params, sim_time]),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen",
             parameters=[nav2_params, sim_time]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="screen",
             parameters=[nav2_params, sim_time]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen",
             parameters=[nav2_params, sim_time, {"default_nav_to_pose_bt_xml": explore_bt}]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[nav2_params, sim_time]),
    ]

    evaluator = Node(
        package="exploration_sim",
        executable="evaluator_node",
        name="mission_evaluator",
        output="screen",
        parameters=[sim_time, {
            "ground_truth_map": os.path.join(sim, "maps", f"{world}.yaml"),
            "world": world,
            "seed": seed,
            "spawn_x": x,
            "spawn_y": y,
            "spawn_yaw": yaw,
            "time_limit_s": time_limit,
            "results_dir": results_dir,
        }],
    )

    explorer = Node(
        condition=IfCondition(LaunchConfiguration("explorer")),
        package="frontier_explorer",
        executable="explorer_node",
        name="frontier_explorer",
        output="screen",
        parameters=[
            os.path.join(bringup, "config", "explorer.yaml"),
            sim_time,
            {
                # Leave a margin for start-up: the evaluator's clock starts
                # when the robot spawns, the explorer's when Nav2 is ready.
                "time_limit_s": time_limit - 30.0,
                "explore_behavior_tree": explore_bt,
                "home_behavior_tree": home_bt,
            },
        ],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", os.path.join(bringup, "rviz", "explore.rviz")],
        parameters=[sim_time],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    shutdown_after_report = RegisterEventHandler(
        OnProcessExit(target_action=evaluator, on_exit=[EmitEvent(event=Shutdown(reason="mission finished"))])
    )

    return [
        simulation,
        evaluator,
        shutdown_after_report,
        TimerAction(period=3.0, actions=[slam]),
        TimerAction(period=5.0, actions=nav2),
        TimerAction(period=10.0, actions=[explorer]),
        rviz,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="apartment", description="apartment | office | warehouse | rooms | intel | fr079"),
        DeclareLaunchArgument("seed", default_value="1", description="spawn pose seed"),
        DeclareLaunchArgument("time_limit_s", default_value="900", description="simulated-time budget"),
        DeclareLaunchArgument("results_dir", default_value="", description="report output directory"),
        DeclareLaunchArgument("sim_rate", default_value="250", description="physics updates/s (250 = real time)"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("explorer", default_value="true",
                              description="start the explorer (false: drive with RViz goals)"),
        OpaqueFunction(function=_setup),
    ])
