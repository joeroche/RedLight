"""Consume an existing PointCloud2 stream; never spawn or command a robot."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("mlai_lidar"))
    sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=str(share / "config/obstacle_detector.yaml")),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("input_topic", default_value="/lidar/points"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("bridge", default_value="false"),
        DeclareLaunchArgument("bridge_config", default_value=str(share / "config/point_cloud_bridge.yaml")),
        Node(package="mlai_lidar", executable="obstacle_detector", name="obstacle_detector",
             parameters=[LaunchConfiguration("config"),
                         {"use_sim_time": sim_time,
                          "input_topic": LaunchConfiguration("input_topic")}], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="mlai_point_cloud_bridge",
             parameters=[{"config_file": LaunchConfiguration("bridge_config"),
                          "use_sim_time": sim_time}],
             condition=IfCondition(LaunchConfiguration("bridge")), output="screen"),
        Node(package="rviz2", executable="rviz2", name="mlai_lidar_rviz",
             arguments=["-d", str(share / "config/lidar.rviz")],
             parameters=[{"use_sim_time": sim_time}],
             condition=IfCondition(LaunchConfiguration("rviz")), output="screen"),
    ])
