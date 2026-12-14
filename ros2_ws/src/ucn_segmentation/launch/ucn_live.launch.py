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
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    rs_launch = os.path.join(
        get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
    ucn = Node(
        package='ucn_segmentation', executable='ucn_node', name='ucn_node', output='screen',
        parameters=[{
            'ucn_root': LaunchConfiguration('ucn_root'),
            'checkpoint_dir': LaunchConfiguration('checkpoint_dir'),
            'output_dir': LaunchConfiguration('output_dir'),
            'show_window': ParameterValue(LaunchConfiguration('show_window'), value_type=bool),
        }])
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='true',
                              description='start the RealSense D405 driver'),
        DeclareLaunchArgument('show_window', default_value='true',
                              description='open the live window (click = segment)'),
        DeclareLaunchArgument('ucn_root', default_value=os.path.expanduser('~/ros2_ws/src/deps/UnseenObjectClustering')),
        DeclareLaunchArgument('checkpoint_dir', default_value=os.path.expanduser('~/data/ucn/checkpoints')),
        DeclareLaunchArgument('output_dir', default_value=os.path.expanduser('~/data/ucn/captures')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(rs_launch),
            launch_arguments={'camera_name': 'd405', 'align_depth.enable': 'true'}.items(),
            condition=IfCondition(LaunchConfiguration('camera'))),
        ucn,
        RegisterEventHandler(OnProcessExit(target_action=ucn, on_exit=[Shutdown()])),
    ])
