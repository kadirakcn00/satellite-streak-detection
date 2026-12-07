"""
Gazebo'da uydu takibi:
    ros2 launch telescope_mount gazebo.launch.py            # Gazebo arayüzüyle
    ros2 launch telescope_mount gazebo.launch.py gui:=false # başsız

Gazebo (fizik) + gazebo_ros2_control (tork arayüzü) + joint_state_broadcaster +
effort_controller + target_publisher (tahmin edilen yol) + gazebo_tracker (bizim PID).
Montür başta azimut 200°, yükseklik 46° civarında durur; hedefe döner, sonra takip eder.
"""

import re
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("telescope_mount"))
    urdf = (share / "urdf/mount_gazebo.urdf").read_text().replace("__CONTROLLERS__", str(share / "config/controllers.yaml"))
    # gazebo_ros2_control URDF'i komut satırı parametresi olarak aktarır: XML yorumları
    # (ve içlerindeki ASCII dışı karakterler) ayrıştırmayı bozuyor -> yorumları at
    urdf = re.sub(r"<!--.*?-->", "", urdf, flags=re.S)
    sim = {"use_sim_time": True}

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py")),
        launch_arguments={"gui": LaunchConfiguration("gui"), "verbose": "false",
                          "world": str(share / "worlds/observatory.world")}.items())
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher",
               parameters=[{"robot_description": urdf}, sim])
    spawn = Node(package="gazebo_ros", executable="spawn_entity.py",
                 arguments=["-topic", "robot_description", "-entity", "telescope_mount"], output="screen")
    jsb = Node(package="controller_manager", executable="spawner", arguments=["joint_state_broadcaster"])
    eff = Node(package="controller_manager", executable="spawner", arguments=["effort_controller"])
    target = Node(package="telescope_mount", executable="target_publisher",
                  parameters=[{"track": LaunchConfiguration("track")}, sim], output="screen")
    tracker = Node(package="telescope_mount", executable="gazebo_tracker",
                   parameters=[{"feedforward": LaunchConfiguration("feedforward")}, sim], output="screen",
                   condition=IfCondition(LaunchConfiguration("tracker")))

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("track", default_value=str(share / "tracks/example_track.json")),
        DeclareLaunchArgument("feedforward", default_value="true"),
        DeclareLaunchArgument("tracker", default_value="true"),
        gazebo, rsp, spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb, eff])),
        RegisterEventHandler(OnProcessExit(target_action=eff, on_exit=[TimerAction(period=1.0, actions=[tracker, target])])),
    ])
