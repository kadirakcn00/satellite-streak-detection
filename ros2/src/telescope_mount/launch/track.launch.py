"""
Uydu takibi demosu:
    ros2 launch telescope_mount track.launch.py              # RViz ile
    ros2 launch telescope_mount track.launch.py rviz:=false  # başsız
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("telescope_mount"))
    urdf = (share / "urdf/mount.urdf").read_text()
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("track", default_value=str(share / "tracks/example_track.json")),
        DeclareLaunchArgument("feedforward", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="telescope_mount", executable="target_publisher",
             parameters=[{"track": LaunchConfiguration("track")}], output="screen"),
        Node(package="telescope_mount", executable="mount_sim",
             parameters=[{"feedforward": LaunchConfiguration("feedforward")}], output="screen"),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz/mount.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
