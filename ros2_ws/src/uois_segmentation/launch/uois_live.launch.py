import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler, Shutdown)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    rs_launch = os.path.join(
        get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
    uois = Node(
        package='uois_segmentation', executable='uois_node', name='uois_node', output='screen',
        parameters=[{
            'uois_root': LaunchConfiguration('uois_root'),
            'checkpoint_dir': LaunchConfiguration('checkpoint_dir'),
            'output_dir': LaunchConfiguration('output_dir'),
        }])
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='true',
                              description='start the RealSense D405 driver'),
        DeclareLaunchArgument('uois_root', default_value=os.path.expanduser('~/ros2_ws/src/deps/uois')),
        DeclareLaunchArgument('checkpoint_dir', default_value=os.path.expanduser('~/data/uois/checkpoints')),
        DeclareLaunchArgument('output_dir', default_value=os.path.expanduser('~/data/uois/captures')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(rs_launch),
            launch_arguments={'camera_name': 'd405', 'align_depth.enable': 'true'}.items(),
            condition=IfCondition(LaunchConfiguration('camera'))),
        uois,
        RegisterEventHandler(OnProcessExit(target_action=uois, on_exit=[Shutdown()])),
    ])
